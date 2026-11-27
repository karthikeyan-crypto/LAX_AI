"""Phase 14: LAX Full Multiprocessing Integration & Optimization Entrypoint.

Coordinates four dedicated processes connected via multiprocessing queues:
1. Audio Process  (capture, 1s pre-roll ring buffer, Silero VAD, wake word "Hey LAX", speaker verification, barge-in, playback)
2. Speech Process (streaming ASR via sherpa-onnx, in-process Piper VITS TTS via sherpa-onnx)
3. Brain Process  (threaded llama-server turn worker, sentence-counted SPEAKING state, persona, emotion, SQLite FTS5 memory, automation)
4. GUI Process    (Tkinter desktop window + pre-composited layered PNG avatar with lip-sync)
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

from lax.core.config import LaxConfig
from lax.core.ipc import EventType, IpcBus, IpcMessage
from lax.core.logging import setup_logger
from lax.core.state_machine import LaxState, StateMachine


def run_audio_process(config_path: Path, bus: IpcBus) -> None:
    """Dedicated Audio Process: imports only audio modules lazily to minimize per-process RAM on 4 GB Windows laptop."""
    import numpy as np

    from lax.audio.barge_in import BargeInController
    from lax.audio.capture import AudioCapture
    from lax.audio.playback import AudioPlayback
    from lax.audio.speaker import SpeakerVerifier
    from lax.audio.vad import VoiceActivityDetector
    from lax.audio.wakeword import WakeWordSpotter

    config = LaxConfig(config_path)
    logger = setup_logger("audio", config)
    logger.info("Audio process started (PID=%d).", os.getpid())

    capture = AudioCapture(config, logger)
    vad = VoiceActivityDetector(config, logger)
    wakeword = WakeWordSpotter(config, logger)
    speaker = SpeakerVerifier(config, logger)

    current_state = LaxState.IDLE
    latest_playback_rms: float = 0.0
    # Wait up to 4.5s for speech to START after "Hey LAX"; once speaking starts, Silero VAD waits until user finishes
    silence_timeout_s: float = max(2.5, float(config.get("audio", "silence_timeout_ms", 900)) / 1000.0 * 4.5)
    listening_entered_at: float = 0.0
    speech_detected_since_wake: bool = False

    # 1-second pre-roll ring buffer (~34 frames @ 30ms/frame) so first words after "Hey LAX" are never clipped
    frame_ms = max(10, int(config.get("audio", "frame_duration_ms", 30)))
    preroll_maxlen = max(15, int(1000 / frame_ms))
    preroll_ring: deque[np.ndarray] = deque(maxlen=preroll_maxlen)

    def on_loudness(rms: float) -> None:
        nonlocal latest_playback_rms
        latest_playback_rms = rms
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(event=EventType.PLAYBACK_LOUDNESS, source="audio", payload={"rms": rms}),
        )

    def on_playback_state(is_playing: bool) -> None:
        evt = EventType.PLAYBACK_STARTED if is_playing else EventType.PLAYBACK_FINISHED
        bus.safe_put(bus.brain_queue, IpcMessage(event=evt, source="audio"))

    def on_sentence_done() -> None:
        bus.safe_put(bus.brain_queue, IpcMessage(event=EventType.SENTENCE_PLAYED, source="audio"))

    playback = AudioPlayback(
        config,
        logger,
        on_loudness=on_loudness,
        on_state_change=on_playback_state,
        on_sentence_done=on_sentence_done,
    )

    def on_barge_in_verified(interrupt_pcm: np.ndarray) -> None:
        playback.stop_and_clear()
        bus.drain_queue(bus.speech_queue)
        msg = IpcMessage(event=EventType.BARGE_IN_TRIGGERED, source="audio")
        bus.safe_put(bus.speech_queue, msg)
        bus.safe_put(bus.brain_queue, msg)

    barge_in = BargeInController(config, speaker, logger, on_barge_in=on_barge_in_verified)
    capture.start()

    try:
        while not bus.shutdown_event.is_set():
            # 1. Process incoming control / TTS messages
            while True:
                msg = bus.safe_get(bus.audio_queue, timeout=0.0)
                if msg is None:
                    break
                if msg.event == EventType.STATE_CHANGE:
                    new_state = LaxState(msg.payload.get("state", "IDLE"))
                    if new_state != current_state:
                        current_state = new_state
                        if current_state in (LaxState.WAKE, LaxState.LISTENING):
                            if listening_entered_at == 0.0:
                                listening_entered_at = time.monotonic()
                                speech_detected_since_wake = False
                        elif current_state == LaxState.IDLE:
                            vad.reset()
                            barge_in.reset()
                            listening_entered_at = 0.0
                            speech_detected_since_wake = False
                elif msg.event == EventType.TTS_AUDIO_CHUNK:
                    pcm_bytes = msg.payload.get("pcm_bytes", b"")
                    if pcm_bytes:
                        pcm_arr = np.frombuffer(pcm_bytes, dtype=np.float32)
                        playback.enqueue_pcm(pcm_arr)
                elif msg.event in (EventType.TTS_STOP_CLEAR, EventType.BARGE_IN_TRIGGERED):
                    playback.stop_and_clear()
                elif msg.event == EventType.SETTINGS_UPDATED:
                    capture.muted = bool(msg.payload.get("mic_muted", False))
                    barge_in.headphone_mode = bool(msg.payload.get("headphone_mode", False))

            # 2. Read next microphone frame
            frame = capture.read_frame(timeout=0.03)
            if frame is None:
                continue

            # 3. Dispatch according to current state
            if current_state == LaxState.IDLE:
                preroll_ring.append(frame)
                if wakeword.is_ready:
                    if wakeword.accept_frame(frame):
                        # Switch local audio state to LISTENING immediately without waiting for IPC roundtrip
                        current_state = LaxState.LISTENING
                        listening_entered_at = time.monotonic()
                        speech_detected_since_wake = False
                        vad.reset()
                        # Feed 1-second pre-roll ring buffer into VAD so seamless speech right after "Hey LAX" is never clipped
                        for pre_frame in preroll_ring:
                            is_act, _ = vad.process_frame(pre_frame)
                            if is_act:
                                speech_detected_since_wake = True
                        preroll_ring.clear()
                        bus.safe_put(bus.brain_queue, IpcMessage(event=EventType.WAKE_DETECTED, source="audio"))
                else:
                    _, completed_utt = vad.process_frame(frame)
                    if completed_utt is not None:
                        verified, score = speaker.verify_utterance(completed_utt)
                        if verified:
                            bus.safe_put(
                                bus.speech_queue,
                                IpcMessage(
                                    event=EventType.AUDIO_UTTERANCE_READY,
                                    source="audio",
                                    payload={
                                        "pcm_bytes": completed_utt.tobytes(),
                                        "speaker_verified": True,
                                        "cosine_score": score,
                                        "require_wake_prefix": True,
                                    },
                                ),
                            )
                        else:
                            reason = (
                                "Voice not enrolled (run enroll_speaker.py)"
                                if not speaker.embedding_path.is_file()
                                else f"Cosine score {score:.2f} below {speaker.threshold:.2f}"
                            )
                            bus.safe_put(
                                bus.gui_queue,
                                IpcMessage(
                                    event=EventType.SPEAKER_REJECTED,
                                    source="audio",
                                    payload={"cosine_score": score, "reason": reason},
                                ),
                            )

            elif current_state in (LaxState.WAKE, LaxState.LISTENING):
                is_active, completed_utt = vad.process_frame(frame)
                if is_active:
                    speech_detected_since_wake = True

                if completed_utt is not None:
                    listening_entered_at = 0.0
                    verified, score = speaker.verify_utterance(completed_utt)
                    if verified:
                        bus.safe_put(
                            bus.speech_queue,
                            IpcMessage(
                                event=EventType.AUDIO_UTTERANCE_READY,
                                source="audio",
                                payload={
                                    "pcm_bytes": completed_utt.tobytes(),
                                    "speaker_verified": True,
                                    "cosine_score": score,
                                    "require_wake_prefix": False,
                                },
                            ),
                        )
                    else:
                        reason = (
                            "Voice not enrolled (run enroll_speaker.py)"
                            if not speaker.embedding_path.is_file()
                            else f"Cosine score {score:.2f} below {speaker.threshold:.2f}"
                        )
                        bus.safe_put(
                            bus.gui_queue,
                            IpcMessage(
                                event=EventType.SPEAKER_REJECTED,
                                source="audio",
                                payload={"cosine_score": score, "reason": reason},
                            ),
                        )
                        bus.safe_put(
                            bus.brain_queue,
                            IpcMessage(
                                event=EventType.SPEAKER_REJECTED,
                                source="audio",
                                payload={"cosine_score": score, "reason": reason},
                            ),
                        )
                elif (
                    not speech_detected_since_wake
                    and listening_entered_at > 0.0
                    and (time.monotonic() - listening_entered_at) >= silence_timeout_s
                ):
                    # Only time out if NO speech started within silence_timeout_s after "Hey LAX"
                    logger.info("No speech started within %.1fs after wake word; returning to IDLE.", silence_timeout_s)
                    vad.reset()
                    current_state = LaxState.IDLE
                    listening_entered_at = 0.0
                    bus.safe_put(
                        bus.brain_queue,
                        IpcMessage(event=EventType.VAD_SPEECH_END, source="audio", payload={"timeout": True}),
                    )

            elif current_state == LaxState.SPEAKING:
                is_speech, _ = vad.process_frame(frame)
                barge_in.process_during_speaking(frame, is_speech, latest_playback_rms)

    finally:
        capture.stop()
        playback.shutdown()
        logger.info("Audio process stopped.")


def run_speech_process(config_path: Path, bus: IpcBus) -> None:
    """Dedicated Speech Process: imports only ASR, in-process Piper TTS, and stateless wake prefix matcher."""
    import numpy as np

    from lax.audio.asr import StreamingAsr
    from lax.audio.tts import PiperTtsEngine
    from lax.audio.wakeword import match_wake_transcript_prefix

    config = LaxConfig(config_path)
    logger = setup_logger("speech", config)
    logger.info("Speech process started (PID=%d).", os.getpid())

    asr = StreamingAsr(config, logger)
    tts = PiperTtsEngine(config, logger)

    while not bus.shutdown_event.is_set():
        msg = bus.safe_get(bus.speech_queue, timeout=0.05)
        if msg is None:
            continue

        if msg.event == EventType.BARGE_IN_TRIGGERED:
            bus.drain_queue(bus.speech_queue)
            continue

        if msg.event == EventType.AUDIO_UTTERANCE_READY:
            pcm_bytes: bytes = msg.payload.get("pcm_bytes", b"")
            verified: bool = bool(msg.payload.get("speaker_verified", False))
            require_wake: bool = bool(msg.payload.get("require_wake_prefix", False))
            if not pcm_bytes:
                continue

            pcm = np.frombuffer(pcm_bytes, dtype=np.float32)
            transcript = asr.transcribe_utterance(pcm)
            if not transcript:
                # Empty ASR transcript -> tell brain to return to IDLE
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.VAD_SPEECH_END, source="speech", payload={"timeout": True}),
                )
                continue

            if require_wake:
                woke, cleaned = match_wake_transcript_prefix(transcript)
                if not woke:
                    continue
                transcript = cleaned or "Hey LAX"

            bus.safe_put(
                bus.gui_queue,
                IpcMessage(event=EventType.ASR_FINAL_TEXT, source="speech", payload={"text": transcript}),
            )
            bus.safe_put(
                bus.brain_queue,
                IpcMessage(
                    event=EventType.ASR_FINAL_TEXT,
                    source="speech",
                    payload={
                        "text": transcript,
                        "pcm_bytes": pcm_bytes,
                        "speaker_verified": verified,
                    },
                ),
            )

        elif msg.event == EventType.TTS_SYNTHESIZE:
            sentence = str(msg.payload.get("sentence", "")).strip()
            if not sentence:
                bus.safe_put(bus.brain_queue, IpcMessage(event=EventType.SENTENCE_PLAYED, source="speech"))
                continue
            pcm_out = tts.synthesize_sentence(sentence)
            if pcm_out.size > 0:
                bus.safe_put(
                    bus.audio_queue,
                    IpcMessage(
                        event=EventType.TTS_AUDIO_CHUNK,
                        source="speech",
                        payload={"pcm_bytes": pcm_out.tobytes()},
                    ),
                )
            else:
                # If TTS is not configured on disk, mark this emitted sentence as played immediately
                bus.safe_put(bus.brain_queue, IpcMessage(event=EventType.SENTENCE_PLAYED, source="speech"))

    logger.info("Speech process stopped.")


def run_brain_process(config_path: Path, bus: IpcBus, root_pid: int) -> None:
    """Dedicated Brain Process: runs event loop on main thread and LLM generation in a worker thread for instant barge-in."""
    import numpy as np

    from lax.automation.audit import AutomationAuditLogger
    from lax.automation.registry import ToolRegistry
    from lax.brain.context import ConversationContext
    from lax.brain.emotion import EmotionEstimator
    from lax.brain.llm_client import LlamaServerClient
    from lax.brain.persona import PersonaEngine
    from lax.memory.consolidation import MemoryConsolidator
    from lax.memory.db import MemoryDatabase
    from lax.memory.retrieval import MemoryRetriever

    config = LaxConfig(config_path)
    logger = setup_logger("brain", config)
    logger.info("Brain process started (PID=%d).", os.getpid())

    fsm_lock = threading.Lock()

    def on_state_transition(evt: object) -> None:
        bus.broadcast_state("brain", fsm.state.value)

    fsm = StateMachine(on_change=on_state_transition)

    def safe_transition(target: LaxState, reason: str = "") -> None:
        with fsm_lock:
            try:
                fsm.transition(target, reason)
            except Exception as exc:
                logger.warning("State transition notice (%s -> %s): %s", fsm.state.value, target.value, exc)

    llm_client = LlamaServerClient(config, logger)
    llm_client.start_server()

    persona = PersonaEngine(config)
    emotion_estimator = EmotionEstimator(config)
    memory_db = MemoryDatabase(config)
    memory_retriever = MemoryRetriever(config, memory_db)
    memory_consolidator = MemoryConsolidator(memory_db, memory_retriever, llm_client, logger)
    context = ConversationContext(config, persona, emotion_estimator, memory_db, memory_retriever)
    audit_logger = AutomationAuditLogger(config)
    tool_registry = ToolRegistry(config, audit_logger)

    turn_generation_active = threading.Event()
    turn_worker: threading.Thread | None = None

    # Exact sentence accounting so LAX stays in SPEAKING until every emitted sentence has finished playing
    sentence_lock = threading.Lock()
    sentences_emitted: int = 0
    sentences_played: int = 0

    last_ram_check = 0.0
    last_consolidation_check = time.monotonic()
    consolidation_interval_s = float(config.get("memory", "consolidation_idle_seconds", 180))
    # 20-second backstop watchdog in Brain so long spoken commands (8-15s) are never cut off by the Brain
    brain_listening_watchdog_s: float = 20.0

    def reset_sentence_counters() -> None:
        nonlocal sentences_emitted, sentences_played
        with sentence_lock:
            sentences_emitted = 0
            sentences_played = 0

    def emit_assistant_sentence(sentence: str) -> None:
        nonlocal sentences_emitted
        with sentence_lock:
            sentences_emitted += 1
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(event=EventType.LLM_SENTENCE_READY, source="brain", payload={"sentence": sentence}),
        )
        bus.safe_put(
            bus.speech_queue,
            IpcMessage(event=EventType.TTS_SYNTHESIZE, source="brain", payload={"sentence": sentence}),
        )

    def check_speaking_complete() -> bool:
        with sentence_lock:
            return not turn_generation_active.is_set() and sentences_played >= sentences_emitted

    def handle_owner_turn_worker(user_text: str, speaker_verified: bool, pcm_bytes: bytes = b"") -> None:
        """Worker thread executing a single conversational or automation turn so main loop can interrupt at any millisecond."""
        reset_sentence_counters()
        turn_generation_active.set()
        try:
            cleaned = user_text.strip()
            if not cleaned:
                safe_transition(LaxState.IDLE, "Empty user turn")
                return

            safe_transition(LaxState.THINKING, "Processing owner turn")

            # 1. Check pending risky automation confirmation first
            if tool_registry.has_pending_confirmation:
                conf_res = tool_registry.handle_confirmation_reply(cleaned, speaker_verified)
                if conf_res is not None:
                    _, reply_msg = conf_res
                    safe_transition(LaxState.SPEAKING, "Speaking confirmation outcome")
                    emit_assistant_sentence(reply_msg)
                    return

            # 2. Check voice memory deletion ("forget that")
            forget_reply = memory_consolidator.check_voice_forget_command(cleaned)
            if forget_reply is not None:
                bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))
                safe_transition(LaxState.SPEAKING, "Speaking memory deletion confirmation")
                emit_assistant_sentence(forget_reply)
                return

            # 3. Check rule-first / grammar-constrained desktop automation
            proposal = tool_registry.match_intent(cleaned, llm_client=llm_client)
            if proposal is not None:
                executed, reply_msg = tool_registry.stage_or_execute(proposal, speaker_verified=speaker_verified)
                if not executed and tool_registry.has_pending_confirmation:
                    bus.safe_put(
                        bus.gui_queue,
                        IpcMessage(
                            event=EventType.AUTOMATION_CONFIRM_REQUEST,
                            source="brain",
                            payload={"prompt": reply_msg},
                        ),
                    )
                safe_transition(LaxState.SPEAKING, "Speaking automation response")
                emit_assistant_sentence(reply_msg)
                return

            # 4. Extract immediate owner preferences/facts into SQLite FTS5
            if memory_consolidator.extract_immediate_facts(cleaned) > 0:
                bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))

            # 5. Evaluate emotion, retrieve 3-5 memories, and build persona prompt
            audio_arr = np.frombuffer(pcm_bytes, dtype=np.float32) if pcm_bytes else None
            decision, emotion_sig, messages = context.build_turn_messages(cleaned, audio_pcm=audio_arr)

            bus.safe_put(
                bus.gui_queue,
                IpcMessage(
                    event=EventType.AVATAR_EXPRESSION,
                    source="brain",
                    payload={
                        "expression": decision.avatar_expression,
                        "mood": decision.mood.value,
                        "emotion": emotion_sig.dominant,
                    },
                ),
            )

            # 6. Speak fixed template or stream sentences from llama-server
            safe_transition(LaxState.SPEAKING, "Streaming LAX response")
            collected_sentences: list[str] = []

            if decision.fixed_reply is not None:
                collected_sentences.append(decision.fixed_reply)
                emit_assistant_sentence(decision.fixed_reply)
            elif llm_client.is_healthy():
                for sentence in llm_client.stream_chat_sentences(messages):
                    if fsm.state in (LaxState.INTERRUPTED, LaxState.LISTENING):
                        break
                    collected_sentences.append(sentence)
                    emit_assistant_sentence(sentence)
            else:
                fallback = persona.get_greeting()
                collected_sentences.append(fallback)
                emit_assistant_sentence(fallback)

            if collected_sentences:
                context.record_completed_turn(
                    cleaned,
                    " ".join(collected_sentences),
                    emotion_name=emotion_sig.dominant,
                )

        except Exception as exc:
            logger.exception("Unhandled error inside Brain turn worker (recovered safely): %s", exc)
            safe_transition(LaxState.IDLE, "Recovered from turn exception")
        finally:
            turn_generation_active.clear()
            if check_speaking_complete() and fsm.state == LaxState.SPEAKING:
                safe_transition(LaxState.IDLE, "All emitted sentences finished playing")

    try:
        while not bus.shutdown_event.is_set():
            try:
                now = time.monotonic()

                # 1. Whole-app RAM health monitor via root_pid
                if now - last_ram_check >= 5.0:
                    last_ram_check = now
                    health = config.check_memory_health(root_pid=root_pid)
                    bus.safe_put(
                        bus.gui_queue,
                        IpcMessage(
                            event=EventType.RAM_WARNING,
                            source="brain",
                            payload={"rss_mb": health.lax_rss_mb, "avail_mb": health.system_available_mb},
                        ),
                    )
                    if health.is_critical:
                        logger.warning(
                            "Critical memory pressure (Total LAX=%.1f MB, Free=%.1f MB). Clearing short-term context cache.",
                            health.lax_rss_mb,
                            health.system_available_mb,
                        )
                        context.clear_short_term()

                # 2. Long 20-second backstop watchdog in Brain (Audio Process decides normal 4.5s initial silence timeout)
                if (
                    fsm.state in (LaxState.WAKE, LaxState.LISTENING)
                    and not turn_generation_active.is_set()
                    and fsm.seconds_in_current_state >= brain_listening_watchdog_s
                ):
                    logger.info("Brain 20s LISTENING watchdog reached; returning to IDLE.")
                    safe_transition(LaxState.IDLE, "20s LISTENING watchdog")

                # 3. Idle memory consolidation (only when IDLE and no worker is active)
                if (
                    fsm.state == LaxState.IDLE
                    and not turn_generation_active.is_set()
                    and fsm.seconds_in_current_state >= 30.0
                    and (now - last_consolidation_check) >= consolidation_interval_s
                ):
                    last_consolidation_check = now
                    if memory_consolidator.run_idle_consolidation() > 0:
                        bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))

                msg = bus.safe_get(bus.brain_queue, timeout=0.04)
                if msg is None:
                    continue

                if msg.event == EventType.WAKE_DETECTED:
                    llm_client.cancel_generation()
                    reset_sentence_counters()
                    safe_transition(LaxState.WAKE, "Wake word 'Hey LAX' detected")
                    safe_transition(LaxState.LISTENING, "Listening for owner utterance")

                elif msg.event == EventType.VAD_SPEECH_END and msg.payload.get("timeout"):
                    if fsm.state in (LaxState.WAKE, LaxState.LISTENING):
                        safe_transition(LaxState.IDLE, "Audio process reported silence timeout")

                elif msg.event == EventType.SPEAKER_REJECTED:
                    logger.info("Ignored voice utterance because speaker verification rejected it.")
                    safe_transition(LaxState.IDLE, "Speaker verification failed")

                elif msg.event == EventType.BARGE_IN_TRIGGERED:
                    llm_client.cancel_generation()
                    reset_sentence_counters()
                    bus.drain_queue(bus.speech_queue)
                    bus.safe_put(bus.audio_queue, IpcMessage(event=EventType.TTS_STOP_CLEAR, source="brain"))
                    safe_transition(LaxState.INTERRUPTED, "Owner barge-in interrupt")
                    safe_transition(LaxState.LISTENING, "Listening after barge-in")

                elif msg.event == EventType.SENTENCE_PLAYED:
                    with sentence_lock:
                        sentences_played += 1
                    if check_speaking_complete() and fsm.state == LaxState.SPEAKING:
                        safe_transition(LaxState.IDLE, "All emitted sentences played")

                elif msg.event in (EventType.ASR_FINAL_TEXT, EventType.USER_TEXT_INPUT):
                    text = str(msg.payload.get("text", ""))
                    verified = bool(msg.payload.get("speaker_verified", True))
                    pcm_bytes = msg.payload.get("pcm_bytes", b"")

                    if turn_generation_active.is_set() or fsm.state == LaxState.SPEAKING:
                        llm_client.cancel_generation()
                        reset_sentence_counters()
                        bus.drain_queue(bus.speech_queue)
                        bus.safe_put(bus.audio_queue, IpcMessage(event=EventType.TTS_STOP_CLEAR, source="brain"))
                        if turn_worker is not None and turn_worker.is_alive():
                            turn_worker.join(timeout=1.0)

                    turn_worker = threading.Thread(
                        target=handle_owner_turn_worker,
                        args=(text, verified, pcm_bytes),
                        daemon=True,
                    )
                    turn_worker.start()

                elif msg.event == EventType.SETTINGS_UPDATED:
                    if "mild_possessiveness" in msg.payload:
                        config._data.setdefault("persona", {})["mild_possessiveness"] = bool(
                            msg.payload["mild_possessiveness"]
                        )

            except Exception as loop_exc:
                logger.exception("Recovered from exception in Brain main event loop: %s", loop_exc)
                safe_transition(LaxState.IDLE, "Recovered from loop error")

    finally:
        llm_client.stop_server()
        logger.info("Brain process stopped.")


def main() -> int:
    """Launch LAX's multiprocess architecture with lazy per-process imports and open the Tkinter desktop companion window."""
    mp.freeze_support()
    root_pid = os.getpid()
    config_path = Path("lax/config.toml").resolve()
    config = LaxConfig(config_path)
    logger = setup_logger("main", config)

    bus = IpcBus()
    processes = [
        mp.Process(target=run_audio_process, args=(config_path, bus), name="LAX-Audio", daemon=True),
        mp.Process(target=run_speech_process, args=(config_path, bus), name="LAX-Speech", daemon=True),
        mp.Process(target=run_brain_process, args=(config_path, bus, root_pid), name="LAX-Brain", daemon=True),
    ]

    for p in processes:
        p.start()
        logger.info("Spawned %s (PID=%s)", p.name, p.pid)

    try:
        from lax.gui.app import LaxDesktopApp

        app = LaxDesktopApp(config, bus)
        app.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by keyboard.")
    finally:
        bus.shutdown_event.set()
        for p in processes:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
        logger.info("LAX shut down cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
