"""Phase 14: LAX Full Multiprocessing Integration & Optimization Entrypoint.

Coordinates 3 child processes (`LAX-Audio`, `LAX-Speech`, `LAX-Brain`) plus the main GUI process connected via multiprocessing queues:
1. LAX-Audio  (capture, short post-wake tail buffer, Silero VAD, English GigaSpeech KWS (configured wake phrase), speaker verification, barge-in, persistent OutputStream playback)
2. LAX-Speech (streaming ASR with partial text emission via sherpa-onnx, in-process Piper VITS TTS via sherpa-onnx)
3. LAX-Brain  (threaded llama-server turn worker, turn-tagged sentence accounting, background idle consolidation, persona, emotion, SQLite FTS5 memory, automation)
4. Main GUI   (Tkinter desktop window + Voice Activity Indicator meter + animated GIF or layered-PNG avatar with lip-sync)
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
    idle_poll_s: float = max(0.01, float(config.get("app", "idle_poll_ms", 25)) / 1000.0)
    # Wait up to post_wake_wait_s (default 4.5s) for speech to START after "Hey LAX"; once speaking starts, Silero VAD waits until user finishes
    post_wake_wait_s: float = max(2.0, float(config.get("audio", "post_wake_wait_s", 4.5)))
    listening_entered_at: float = 0.0
    speech_detected_since_wake: bool = False
    last_mic_level_emit: float = 0.0

    # Short post-wake tail buffer (default 220ms) so seamless speech right after "Hey LAX" is captured without feeding the full wake phrase into VAD
    frame_ms = max(10, int(config.get("audio", "frame_duration_ms", 30)))
    preroll_ms = max(0, int(config.get("audio", "preroll_ms", 220)))
    preroll_maxlen = max(1, int(preroll_ms / frame_ms)) if preroll_ms > 0 else 1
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

    def on_sentence_done(turn_id: int) -> None:
        bus.safe_put(
            bus.brain_queue,
            IpcMessage(event=EventType.SENTENCE_PLAYED, source="audio", payload={"turn_id": turn_id}),
        )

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
                    chunk_turn_id = int(msg.payload.get("turn_id", 0))
                    if pcm_bytes:
                        pcm_arr = np.frombuffer(pcm_bytes, dtype=np.float32)
                        playback.enqueue_pcm(chunk_turn_id, pcm_arr)
                elif msg.event == EventType.TTS_STOP_CLEAR:
                    new_tid = msg.payload.get("turn_id")
                    playback.stop_and_clear(new_turn_id=int(new_tid) if new_tid is not None else None)
                elif msg.event == EventType.BARGE_IN_TRIGGERED:
                    playback.stop_and_clear()
                elif msg.event == EventType.SETTINGS_UPDATED:
                    capture.muted = bool(msg.payload.get("mic_muted", False))
                    barge_in.headphone_mode = bool(msg.payload.get("headphone_mode", False))

            # 2. Read next microphone frame
            frame = capture.read_frame(timeout=idle_poll_s)
            if frame is None:
                continue

            now = time.monotonic()
            mic_rms = float(np.sqrt(np.mean(np.square(frame)))) if frame.size > 0 else 0.0
            if now - last_mic_level_emit >= 0.10:
                last_mic_level_emit = now
                bus.safe_put(
                    bus.gui_queue,
                    IpcMessage(
                        event=EventType.MIC_LEVEL,
                        source="audio",
                        payload={
                            "rms": mic_rms,
                            "speech_active": current_state in (LaxState.WAKE, LaxState.LISTENING) and speech_detected_since_wake,
                        },
                    ),
                )

            # 3. Dispatch according to current state
            if current_state == LaxState.IDLE:
                preroll_ring.append(frame)
                if wakeword.is_ready and wakeword.accept_frame(frame):
                    # Switch local audio state to LISTENING immediately without waiting for IPC roundtrip
                    current_state = LaxState.LISTENING
                    listening_entered_at = time.monotonic()
                    speech_detected_since_wake = False
                    vad.reset()
                    # Start with fresh microphone frames after the wake phrase.
                    # Do not feed wake-phrase tail audio into VAD as if it were the user's command.
                    preroll_ring.clear()
                    bus.safe_put(bus.brain_queue, IpcMessage(event=EventType.WAKE_DETECTED, source="audio"))

            elif current_state in (LaxState.WAKE, LaxState.LISTENING):
                is_active, completed_utt = vad.process_frame(frame)
                if is_active:
                    speech_detected_since_wake = True

                if completed_utt is not None and speech_detected_since_wake:
                    listening_entered_at = 0.0
                    sample_rate = int(config.get("audio", "sample_rate", 16000))
                    duration_s = float(completed_utt.size) / max(1, sample_rate)
                    input_rms = float(np.sqrt(np.mean(np.square(completed_utt)))) if completed_utt.size else 0.0
                    input_peak = float(np.max(np.abs(completed_utt))) if completed_utt.size else 0.0
                    logger.info(
                        "Speaker input: duration=%.2fs, RMS=%.4f, peak=%.4f",
                        duration_s, input_rms, input_peak,
                    )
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
                    and (time.monotonic() - listening_entered_at) >= post_wake_wait_s
                ):
                    # Only time out if NO post-wake speech started within post_wake_wait_s after "Hey LAX"
                    logger.info("No speech started within %.1fs after wake word; returning to IDLE.", post_wake_wait_s)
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
    """Dedicated Speech Process: imports only ASR, in-process Piper TTS, and stateless wake prefix stripper."""
    import numpy as np

    from lax.audio.asr import StreamingAsr
    from lax.audio.tts import PiperTtsEngine
    from lax.audio.wakeword import strip_leading_wake_phrase

    config = LaxConfig(config_path)
    logger = setup_logger("speech", config)
    logger.info("Speech process started (PID=%d).", os.getpid())

    idle_poll_s: float = max(0.01, float(config.get("app", "idle_poll_ms", 25)) / 1000.0)
    asr = StreamingAsr(config, logger)
    tts = PiperTtsEngine(config, logger)

    def emit_partial(partial_text: str) -> None:
        cleaned_p = strip_leading_wake_phrase(partial_text)
        if cleaned_p:
            bus.safe_put(
                bus.gui_queue,
                IpcMessage(event=EventType.ASR_PARTIAL_TEXT, source="speech", payload={"text": cleaned_p}),
            )

    while not bus.shutdown_event.is_set():
        msg = bus.safe_get(bus.speech_queue, timeout=idle_poll_s)
        if msg is None:
            continue

        if msg.event == EventType.BARGE_IN_TRIGGERED:
            bus.drain_queue(bus.speech_queue)
            continue

        if msg.event == EventType.AUDIO_UTTERANCE_READY:
            pcm_bytes: bytes = msg.payload.get("pcm_bytes", b"")
            verified: bool = bool(msg.payload.get("speaker_verified", False))
            if not pcm_bytes:
                continue

            pcm = np.frombuffer(pcm_bytes, dtype=np.float32)
            raw_transcript = asr.transcribe_utterance(pcm, on_partial=emit_partial)
            transcript = strip_leading_wake_phrase(raw_transcript)
            if not transcript:
                # Empty ASR transcript (or user only said "Hey LAX") -> tell brain to return to IDLE
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.VAD_SPEECH_END, source="speech", payload={"timeout": True}),
                )
                continue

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
            turn_id = int(msg.payload.get("turn_id", 0))
            if not sentence:
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.SENTENCE_PLAYED, source="speech", payload={"turn_id": turn_id}),
                )
                continue
            pcm_out = tts.synthesize_sentence(sentence)
            if pcm_out.size > 0:
                bus.safe_put(
                    bus.audio_queue,
                    IpcMessage(
                        event=EventType.TTS_AUDIO_CHUNK,
                        source="speech",
                        payload={"pcm_bytes": pcm_out.tobytes(), "turn_id": turn_id},
                    ),
                )
            else:
                # If TTS is not configured on disk, mark this emitted sentence as played immediately
                bus.safe_put(
                    bus.brain_queue,
                    IpcMessage(event=EventType.SENTENCE_PLAYED, source="speech", payload={"turn_id": turn_id}),
                )

    logger.info("Speech process stopped.")


def run_brain_process(config_path: Path, bus: IpcBus, root_pid: int) -> None:
    """Dedicated Brain Process: runs event loop on main thread and LLM generation in a worker thread for instant barge-in."""
    import numpy as np

    from lax.audio.wakeword import strip_leading_wake_phrase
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
    consolidation_active = threading.Event()
    turn_worker: threading.Thread | None = None

    # Turn-tagged sentence accounting so stale in-flight audio never corrupts the active turn's counters
    sentence_lock = threading.Lock()
    current_turn_id: int = 0
    sentences_emitted: int = 0
    sentences_played: int = 0

    idle_poll_s: float = max(0.01, float(config.get("app", "idle_poll_ms", 25)) / 1000.0)
    speak_greeting_on_wake: bool = bool(config.get("persona", "speak_greeting_on_wake", False))
    last_ram_check = 0.0
    last_consolidation_check = time.monotonic()
    consolidation_interval_s = float(config.get("memory", "consolidation_idle_seconds", 180))
    brain_listening_watchdog_s: float = float(config.get("app", "listening_watchdog_s", 20.0))
    brain_speaking_watchdog_s: float = float(config.get("app", "speaking_watchdog_s", 35.0))

    def start_new_turn() -> int:
        nonlocal current_turn_id, sentences_emitted, sentences_played
        with sentence_lock:
            current_turn_id += 1
            sentences_emitted = 0
            sentences_played = 0
            tid = current_turn_id
        bus.safe_put(
            bus.audio_queue,
            IpcMessage(event=EventType.TTS_STOP_CLEAR, source="brain", payload={"turn_id": tid}),
        )
        return tid

    def emit_assistant_sentence(sentence: str, turn_id: int) -> None:
        nonlocal sentences_emitted
        with sentence_lock:
            if turn_id != current_turn_id:
                return
            sentences_emitted += 1
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(
                event=EventType.LLM_SENTENCE_READY,
                source="brain",
                payload={"sentence": sentence, "turn_id": turn_id},
            ),
        )
        bus.safe_put(
            bus.speech_queue,
            IpcMessage(
                event=EventType.TTS_SYNTHESIZE,
                source="brain",
                payload={"sentence": sentence, "turn_id": turn_id},
            ),
        )

    def check_speaking_complete() -> bool:
        with sentence_lock:
            return not turn_generation_active.is_set() and sentences_played >= sentences_emitted

    def transition_after_speaking_done(reason: str) -> None:
        """Return to LISTENING if a risky automation confirmation is waiting for 'yes confirm', else IDLE."""
        if tool_registry.has_pending_confirmation:
            safe_transition(LaxState.LISTENING, f"{reason} (awaiting spoken confirmation)")
        else:
            safe_transition(LaxState.IDLE, reason)

    def run_consolidation_background() -> None:
        """Background daemon worker for idle memory consolidation so the Brain event loop never blocks."""
        consolidation_active.set()
        try:
            if memory_consolidator.run_idle_consolidation() > 0:
                bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))
        except Exception as exc:
            logger.warning("Background idle consolidation error: %s", exc)
        finally:
            consolidation_active.clear()

    def handle_owner_turn_worker(user_text: str, speaker_verified: bool, pcm_bytes: bytes, turn_id: int) -> None:
        """Worker thread executing a single conversational or automation turn so main loop can interrupt at any millisecond."""
        turn_generation_active.set()
        try:
            cleaned = strip_leading_wake_phrase(user_text.strip())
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
                    emit_assistant_sentence(reply_msg, turn_id)
                    return

            # 2. Check voice memory deletion ("forget that")
            forget_reply = memory_consolidator.check_voice_forget_command(cleaned)
            if forget_reply is not None:
                bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))
                safe_transition(LaxState.SPEAKING, "Speaking memory deletion confirmation")
                emit_assistant_sentence(forget_reply, turn_id)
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
                emit_assistant_sentence(reply_msg, turn_id)
                return

            # 4. Evaluate emotion, retrieve 3-5 memories, and build persona prompt (checked BEFORE fact extraction!)
            audio_arr = np.frombuffer(pcm_bytes, dtype=np.float32) if pcm_bytes else None
            decision, emotion_sig, messages = context.build_turn_messages(cleaned, audio_pcm=audio_arr)

            # 5. Extract immediate owner preferences/facts into SQLite FTS5 only on non-distress turns
            if not decision.is_distress:
                if memory_consolidator.extract_immediate_facts(cleaned) > 0:
                    bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))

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
                emit_assistant_sentence(decision.fixed_reply, turn_id)
            elif llm_client.is_healthy():
                for sentence in llm_client.stream_chat_sentences(messages):
                    with sentence_lock:
                        aborted = turn_id != current_turn_id
                    if aborted or fsm.state in (LaxState.INTERRUPTED, LaxState.LISTENING):
                        break
                    collected_sentences.append(sentence)
                    emit_assistant_sentence(sentence, turn_id)
            else:
                offline_reply = persona.get_llm_offline_reply()
                collected_sentences.append(offline_reply)
                emit_assistant_sentence(offline_reply, turn_id)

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
                transition_after_speaking_done("All emitted sentences finished playing")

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
                            payload={
                                "rss_mb": health.lax_rss_mb,
                                "avail_mb": health.system_available_mb,
                                "is_warning": health.is_warning,
                                "is_critical": health.is_critical,
                            },
                        ),
                    )
                    if health.is_critical:
                        logger.warning(
                            "Critical memory pressure (Total LAX=%.1f MB, Free=%.1f MB). Clearing short-term context cache.",
                            health.lax_rss_mb,
                            health.system_available_mb,
                        )
                        context.clear_short_term()

                # 2. Long LISTENING and SPEAKING backstop watchdogs in Brain
                if (
                    fsm.state in (LaxState.WAKE, LaxState.LISTENING)
                    and not turn_generation_active.is_set()
                    and fsm.seconds_in_current_state >= brain_listening_watchdog_s
                ):
                    logger.info("Brain %.1fs LISTENING watchdog reached; returning to IDLE.", brain_listening_watchdog_s)
                    safe_transition(LaxState.IDLE, "LISTENING watchdog")

                if (
                    fsm.state == LaxState.SPEAKING
                    and not turn_generation_active.is_set()
                    and fsm.seconds_in_current_state >= brain_speaking_watchdog_s
                ):
                    logger.warning("Brain %.1fs SPEAKING watchdog reached; forcing return from SPEAKING.", brain_speaking_watchdog_s)
                    transition_after_speaking_done("SPEAKING watchdog")

                # 3. Idle memory consolidation in a background daemon thread so wake/barge-in events never wait
                if (
                    fsm.state == LaxState.IDLE
                    and not turn_generation_active.is_set()
                    and not consolidation_active.is_set()
                    and fsm.seconds_in_current_state >= 30.0
                    and (now - last_consolidation_check) >= consolidation_interval_s
                ):
                    last_consolidation_check = now
                    threading.Thread(target=run_consolidation_background, daemon=True).start()

                msg = bus.safe_get(bus.brain_queue, timeout=idle_poll_s)
                if msg is None:
                    continue

                if msg.event == EventType.WAKE_DETECTED:
                    llm_client.cancel_generation()
                    tid = start_new_turn()
                    safe_transition(LaxState.WAKE, "Wake word 'Hey LAX' detected")
                    if speak_greeting_on_wake:
                        emit_assistant_sentence(persona.get_greeting(), tid)
                    safe_transition(LaxState.LISTENING, "Listening for owner utterance")

                elif msg.event == EventType.VAD_SPEECH_END and msg.payload.get("timeout"):
                    if fsm.state in (LaxState.WAKE, LaxState.LISTENING):
                        safe_transition(LaxState.IDLE, "Audio process reported silence timeout")

                elif msg.event == EventType.SPEAKER_REJECTED:
                    logger.info("Ignored voice utterance because speaker verification rejected it.")
                    safe_transition(LaxState.IDLE, "Speaker verification failed")

                elif msg.event == EventType.BARGE_IN_TRIGGERED:
                    llm_client.cancel_generation()
                    bus.drain_queue(bus.speech_queue)
                    start_new_turn()
                    safe_transition(LaxState.INTERRUPTED, "Owner barge-in interrupt")
                    safe_transition(LaxState.LISTENING, "Listening after barge-in")

                elif msg.event == EventType.SENTENCE_PLAYED:
                    played_tid = int(msg.payload.get("turn_id", current_turn_id))
                    with sentence_lock:
                        if played_tid == current_turn_id:
                            sentences_played += 1
                    if check_speaking_complete() and fsm.state == LaxState.SPEAKING:
                        transition_after_speaking_done("All emitted sentences played")

                elif msg.event in (EventType.ASR_FINAL_TEXT, EventType.USER_TEXT_INPUT):
                    text = str(msg.payload.get("text", ""))
                    verified = bool(msg.payload.get("speaker_verified", True))
                    pcm_bytes = msg.payload.get("pcm_bytes", b"")

                    if turn_generation_active.is_set() or fsm.state == LaxState.SPEAKING:
                        llm_client.cancel_generation()
                        bus.drain_queue(bus.speech_queue)
                        if turn_worker is not None and turn_worker.is_alive():
                            turn_worker.join(timeout=1.0)

                    tid = start_new_turn()
                    turn_worker = threading.Thread(
                        target=handle_owner_turn_worker,
                        args=(text, verified, pcm_bytes, tid),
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
    """Launch LAX's multiprocess architecture (3 child processes + main GUI process) with lazy per-process imports."""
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
