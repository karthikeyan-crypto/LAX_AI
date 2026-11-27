"""Phase 14: LAX Full Multiprocessing Integration & Optimization Entrypoint.

Coordinates four dedicated processes connected via multiprocessing queues:
1. Audio Process  (capture, Silero VAD, wake word "Hey LAX", speaker verification, barge-in, playback)
2. Speech Process (streaming ASR via sherpa-onnx, sentence-by-sentence Piper TTS)
3. Brain Process  (llama-server manager, persona engine, emotion awareness, SQLite FTS5 memory, automation registry)
4. GUI Process    (Tkinter desktop window + pre-composited layered PNG avatar with lip-sync)
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from lax.audio.asr import StreamingAsr
from lax.audio.barge_in import BargeInController
from lax.audio.capture import AudioCapture
from lax.audio.playback import AudioPlayback
from lax.audio.speaker import SpeakerVerifier
from lax.audio.tts import PiperTtsEngine
from lax.audio.vad import VoiceActivityDetector
from lax.audio.wakeword import WakeWordSpotter
from lax.automation.audit import AutomationAuditLogger
from lax.automation.registry import ToolRegistry
from lax.brain.context import ConversationContext
from lax.brain.emotion import EmotionEstimator
from lax.brain.llm_client import LlamaServerClient
from lax.brain.persona import PersonaEngine
from lax.core.config import LaxConfig
from lax.core.ipc import EventType, IpcBus, IpcMessage
from lax.core.logging import setup_logger
from lax.core.state_machine import LaxState, StateMachine
from lax.gui.app import LaxDesktopApp
from lax.memory.consolidation import MemoryConsolidator
from lax.memory.db import MemoryDatabase
from lax.memory.retrieval import MemoryRetriever


def run_audio_process(config_path: Path, bus: IpcBus) -> None:
    """Dedicated Audio Process: microphone capture, VAD, wake word, speaker verification, playback, and barge-in."""
    config = LaxConfig(config_path)
    logger = setup_logger("audio", config)
    logger.info("Audio process started.")

    capture = AudioCapture(config, logger)
    vad = VoiceActivityDetector(config, logger)
    wakeword = WakeWordSpotter(config, logger)
    speaker = SpeakerVerifier(config, logger)
    current_state = LaxState.IDLE
    latest_playback_rms: float = 0.0

    def on_loudness(rms: float) -> None:
        nonlocal latest_playback_rms
        latest_playback_rms = rms
        bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.PLAYBACK_LOUDNESS, source="audio", payload={"rms": rms}))

    def on_playback_state(is_playing: bool) -> None:
        evt = EventType.PLAYBACK_STARTED if is_playing else EventType.PLAYBACK_FINISHED
        bus.safe_put(bus.brain_queue, IpcMessage(event=evt, source="audio"))

    playback = AudioPlayback(config, logger, on_loudness=on_loudness, on_state_change=on_playback_state)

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
            # 1. Check incoming control/TTS messages
            while True:
                msg = bus.safe_get(bus.audio_queue, timeout=0.0)
                if msg is None:
                    break
                if msg.event == EventType.STATE_CHANGE:
                    current_state = LaxState(msg.payload.get("state", "IDLE"))
                    if current_state == LaxState.IDLE:
                        vad.reset()
                        barge_in.reset()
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

            # 3. Process based on current state
            if current_state == LaxState.IDLE:
                if wakeword.is_ready:
                    if wakeword.accept_frame(frame):
                        bus.safe_put(bus.brain_queue, IpcMessage(event=EventType.WAKE_DETECTED, source="audio"))
                else:
                    # Fallback when KWS ONNX files are not yet downloaded: use VAD + ASR prefix check
                    _, completed_utt = vad.process_frame(frame)
                    if completed_utt is not None:
                        verified, score = speaker.verify_utterance(completed_utt)
                        bus.safe_put(
                            bus.speech_queue,
                            IpcMessage(
                                event=EventType.AUDIO_UTTERANCE_READY,
                                source="audio",
                                payload={
                                    "pcm_bytes": completed_utt.tobytes(),
                                    "speaker_verified": verified,
                                    "cosine_score": score,
                                    "require_wake_prefix": True,
                                },
                            ),
                        )

            elif current_state in (LaxState.WAKE, LaxState.LISTENING):
                _, completed_utt = vad.process_frame(frame)
                if completed_utt is not None:
                    # Speaker verification runs only on the utterance after the wake word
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
                        bus.safe_put(
                            bus.brain_queue,
                            IpcMessage(
                                event=EventType.SPEAKER_REJECTED,
                                source="audio",
                                payload={"cosine_score": score},
                            ),
                        )

            elif current_state == LaxState.SPEAKING:
                is_speech, _ = vad.process_frame(frame)
                barge_in.process_during_speaking(frame, is_speech, latest_playback_rms)

    finally:
        capture.stop()
        playback.shutdown()
        logger.info("Audio process stopped.")


def run_speech_process(config_path: Path, bus: IpcBus) -> None:
    """Dedicated Speech Process: streaming ASR (sherpa-onnx) and sentence-by-sentence Piper TTS."""
    config = LaxConfig(config_path)
    logger = setup_logger("speech", config)
    logger.info("Speech process started.")

    asr = StreamingAsr(config, logger)
    tts = PiperTtsEngine(config, logger)
    wakeword = WakeWordSpotter(config, logger)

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
                continue

            if require_wake:
                woke, cleaned = wakeword.match_transcript_fallback(transcript)
                if not woke:
                    continue
                transcript = cleaned or "Hey LAX"

            bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.ASR_FINAL_TEXT, source="speech", payload={"text": transcript}))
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

    logger.info("Speech process stopped.")


def run_brain_process(config_path: Path, bus: IpcBus) -> None:
    """Dedicated Brain Process: State Machine, llama-server, Persona, Emotion, SQLite Memory, and Automation."""
    config = LaxConfig(config_path)
    logger = setup_logger("brain", config)
    logger.info("Brain process started.")

    def on_state_transition(evt: object) -> None:
        bus.broadcast_state("brain", fsm.state.value)

    fsm = StateMachine(on_change=on_state_transition)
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

    last_ram_check = 0.0
    last_consolidation_check = time.monotonic()
    consolidation_interval_s = float(config.get("memory", "consolidation_idle_seconds", 180))

    def emit_assistant_sentence(sentence: str) -> None:
        bus.safe_put(
            bus.gui_queue,
            IpcMessage(event=EventType.LLM_SENTENCE_READY, source="brain", payload={"sentence": sentence}),
        )
        bus.safe_put(
            bus.speech_queue,
            IpcMessage(event=EventType.TTS_SYNTHESIZE, source="brain", payload={"sentence": sentence}),
        )

    def handle_owner_turn(user_text: str, speaker_verified: bool, pcm_bytes: bytes = b"") -> None:
        cleaned = user_text.strip()
        if not cleaned:
            fsm.transition(LaxState.IDLE, "Empty user turn")
            return

        fsm.transition(LaxState.THINKING, "Processing owner turn")

        # 1. Check pending risky automation confirmation first
        if tool_registry.has_pending_confirmation:
            conf_res = tool_registry.handle_confirmation_reply(cleaned, speaker_verified)
            if conf_res is not None:
                _, reply_msg = conf_res
                fsm.transition(LaxState.SPEAKING, "Speaking confirmation outcome")
                emit_assistant_sentence(reply_msg)
                fsm.transition(LaxState.IDLE, "Completed automation confirmation")
                return

        # 2. Check voice memory deletion ("forget that")
        forget_reply = memory_consolidator.check_voice_forget_command(cleaned)
        if forget_reply is not None:
            bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))
            fsm.transition(LaxState.SPEAKING, "Speaking memory deletion confirmation")
            emit_assistant_sentence(forget_reply)
            fsm.transition(LaxState.IDLE, "Completed memory deletion")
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
            fsm.transition(LaxState.SPEAKING, "Speaking automation response")
            emit_assistant_sentence(reply_msg)
            fsm.transition(LaxState.IDLE, "Automation turn complete")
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
        fsm.transition(LaxState.SPEAKING, "Streaming LAX response")
        collected_sentences: list[str] = []

        if decision.fixed_reply is not None:
            collected_sentences.append(decision.fixed_reply)
            emit_assistant_sentence(decision.fixed_reply)
        elif llm_client.is_healthy():
            for sentence in llm_client.stream_chat_sentences(messages):
                if fsm.state == LaxState.INTERRUPTED:
                    break
                collected_sentences.append(sentence)
                emit_assistant_sentence(sentence)
        else:
            fallback = persona.get_greeting()
            collected_sentences.append(fallback)
            emit_assistant_sentence(fallback)

        if collected_sentences:
            context.record_completed_turn(cleaned, " ".join(collected_sentences), emotion_name=emotion_sig.dominant)

        if fsm.state != LaxState.INTERRUPTED:
            fsm.transition(LaxState.IDLE, "Turn response complete")

    try:
        while not bus.shutdown_event.is_set():
            now = time.monotonic()

            # Periodic RAM health monitor with psutil
            if now - last_ram_check >= 5.0:
                last_ram_check = now
                health = config.check_memory_health()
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
                        "Critical memory pressure (LAX=%.1f MB, Free=%.1f MB). Clearing short-term context cache.",
                        health.lax_rss_mb,
                        health.system_available_mb,
                    )
                    context.clear_short_term()

            # Idle memory consolidation
            if (
                fsm.state == LaxState.IDLE
                and fsm.seconds_in_current_state >= 30.0
                and (now - last_consolidation_check) >= consolidation_interval_s
            ):
                last_consolidation_check = now
                if memory_consolidator.run_idle_consolidation() > 0:
                    bus.safe_put(bus.gui_queue, IpcMessage(event=EventType.MEMORY_UPDATED, source="brain"))

            msg = bus.safe_get(bus.brain_queue, timeout=0.05)
            if msg is None:
                continue

            if msg.event == EventType.WAKE_DETECTED:
                fsm.transition(LaxState.WAKE, "Wake word 'Hey LAX' detected")
                fsm.transition(LaxState.LISTENING, "Listening for owner utterance")

            elif msg.event == EventType.SPEAKER_REJECTED:
                logger.info("Ignored voice utterance because speaker verification rejected it.")
                fsm.transition(LaxState.IDLE, "Speaker verification failed")

            elif msg.event == EventType.BARGE_IN_TRIGGERED:
                llm_client.cancel_generation()
                fsm.transition(LaxState.INTERRUPTED, "Owner barge-in interrupt")
                fsm.transition(LaxState.LISTENING, "Listening after barge-in")

            elif msg.event in (EventType.ASR_FINAL_TEXT, EventType.USER_TEXT_INPUT):
                text = str(msg.payload.get("text", ""))
                verified = bool(msg.payload.get("speaker_verified", True))
                pcm_bytes = msg.payload.get("pcm_bytes", b"")
                handle_owner_turn(text, speaker_verified=verified, pcm_bytes=pcm_bytes)

            elif msg.event == EventType.SETTINGS_UPDATED:
                if "mild_possessiveness" in msg.payload:
                    config._data.setdefault("persona", {})["mild_possessiveness"] = bool(
                        msg.payload["mild_possessiveness"]
                    )

    finally:
        llm_client.stop_server()
        logger.info("Brain process stopped.")


def main() -> int:
    """Launch LAX's multiprocess architecture and open the Tkinter desktop companion window."""
    mp.freeze_support()
    config_path = Path("lax/config.toml").resolve()
    config = LaxConfig(config_path)
    logger = setup_logger("main", config)

    bus = IpcBus()
    processes = [
        mp.Process(target=run_audio_process, args=(config_path, bus), name="LAX-Audio", daemon=True),
        mp.Process(target=run_speech_process, args=(config_path, bus), name="LAX-Speech", daemon=True),
        mp.Process(target=run_brain_process, args=(config_path, bus), name="LAX-Brain", daemon=True),
    ]

    for p in processes:
        p.start()
        logger.info("Spawned %s (PID=%s)", p.name, p.pid)

    try:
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
