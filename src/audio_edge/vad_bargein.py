"""Frame-based energy Voice Activity Detection (VAD) and acoustic barge-in detector.

Specifications:
  - Frame length: 20 ms (320 samples @ 16 kHz, 960 samples @ 48 kHz)
  - Energy threshold: RMS > 0.035 for 3 consecutive frames triggers speech start
  - When agent audio is playing (`agent_is_playing=True`):
      1. Emits `barge_in` control payload:
         {"event": "barge_in", "type": "control", "action": "barge_in",
          "is_interruption": True, "session_id": ..., "timestamp_ms": ...}
      2. Triggers local speaker mute callback immediately (< 50 ms)
      3. Signals server to flush active egress audio queue
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class BargeInEvent:
    """Control signal emitted when caller interrupts agent playback."""

    session_id: str
    timestamp_ms: int
    rms_energy: float
    dbfs: float
    detection_latency_ms: float
    mute_executed_ms: float
    event: str = "barge_in"
    is_interruption: bool = True

    def to_control_payload(self) -> dict[str, object]:
        return {
            "event": self.event,
            "type": "control",
            "action": "barge_in",
            "is_interruption": self.is_interruption,
            "session_id": self.session_id,
            "timestamp_ms": self.timestamp_ms,
            "rms_energy": round(self.rms_energy, 5),
            "dbfs": round(self.dbfs, 2),
            "detection_latency_ms": round(self.detection_latency_ms, 2),
            "mute_executed_ms": round(self.mute_executed_ms, 2),
        }


@dataclass
class VADFrameResult:
    """Per-frame VAD classification result."""

    is_speech: bool
    speech_started: bool
    speech_ended: bool
    rms_energy: float
    dbfs: float
    barge_in_event: Optional[BargeInEvent] = None


class VADBargeInDetector:
    """20 ms frame energy VAD with deterministic 3-frame onset and barge-in signaling."""

    def __init__(
        self,
        session_id: str = "default-session",
        sample_rate_hz: int = 16000,
        frame_duration_ms: int = 20,
        rms_threshold: float = 0.035,
        consecutive_frames_required: int = 3,
        hangover_frames: int = 15,
        on_local_mute: Optional[Callable[[], None]] = None,
    ) -> None:
        self.session_id = session_id
        self.sample_rate_hz = sample_rate_hz
        self.frame_duration_ms = frame_duration_ms
        self.frame_samples = int(sample_rate_hz * frame_duration_ms / 1000)
        self.rms_threshold = rms_threshold
        self.consecutive_frames_required = consecutive_frames_required
        self.hangover_frames = hangover_frames
        self.on_local_mute = on_local_mute

        self.agent_is_playing: bool = False
        self.local_muted: bool = False
        self._active_speech: bool = False
        self._consecutive_above: int = 0
        self._consecutive_below: int = 0
        self._onset_start_perf_ns: Optional[int] = None

    def reset(self) -> None:
        self._active_speech = False
        self._consecutive_above = 0
        self._consecutive_below = 0
        self._onset_start_perf_ns = None
        self.local_muted = False

    def set_agent_playing(self, playing: bool) -> None:
        self.agent_is_playing = playing
        if playing:
            self.local_muted = False

    @staticmethod
    def compute_rms_and_dbfs(frame: np.ndarray) -> tuple[float, float]:
        x = np.asarray(frame, dtype=np.float32)
        if x.size == 0:
            return 0.0, -120.0
        rms = float(np.sqrt(np.mean(x ** 2)))
        dbfs = 20.0 * math.log10(max(rms, 1e-6))
        return rms, dbfs

    def process_frame(self, frame: np.ndarray, timestamp_ms: Optional[int] = None) -> VADFrameResult:
        """Analyze one 20 ms PCM float32 frame in [-1.0, 1.0]."""
        now_ns = time.perf_counter_ns()
        ts_ms = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)

        rms, dbfs = self.compute_rms_and_dbfs(frame)
        above = rms > self.rms_threshold

        speech_started = False
        speech_ended = False
        barge_in_event: Optional[BargeInEvent] = None

        if above:
            if self._consecutive_above == 0:
                self._onset_start_perf_ns = now_ns
            self._consecutive_above += 1
            self._consecutive_below = 0

            if not self._active_speech and self._consecutive_above >= self.consecutive_frames_required:
                self._active_speech = True
                speech_started = True
                if self.agent_is_playing:
                    mute_start_ns = time.perf_counter_ns()
                    self.local_muted = True
                    self.agent_is_playing = False
                    if self.on_local_mute is not None:
                        self.on_local_mute()
                    mute_elapsed_ms = (time.perf_counter_ns() - mute_start_ns) / 1_000_000.0
                    # Include frame accumulation (3 * 20 ms = 60 ms) + processing delta
                    proc_ms = (
                        (now_ns - self._onset_start_perf_ns) / 1_000_000.0
                        if self._onset_start_perf_ns is not None
                        else 0.0
                    )
                    frame_accum_ms = (self.consecutive_frames_required - 1) * self.frame_duration_ms
                    barge_in_event = BargeInEvent(
                        session_id=self.session_id,
                        timestamp_ms=ts_ms,
                        rms_energy=rms,
                        dbfs=dbfs,
                        detection_latency_ms=max(frame_accum_ms, proc_ms),
                        mute_executed_ms=mute_elapsed_ms,
                    )
        else:
            self._consecutive_above = 0
            self._onset_start_perf_ns = None
            if self._active_speech:
                self._consecutive_below += 1
                if self._consecutive_below >= self.hangover_frames:
                    self._active_speech = False
                    speech_ended = True
                    self._consecutive_below = 0

        return VADFrameResult(
            is_speech=self._active_speech,
            speech_started=speech_started,
            speech_ended=speech_ended,
            rms_energy=rms,
            dbfs=dbfs,
            barge_in_event=barge_in_event,
        )

    def process_pcm16_stream(self, pcm_bytes: bytes) -> list[VADFrameResult]:
        """Split arbitrary PCM16 byte buffer into 20 ms frames and evaluate VAD."""
        if not pcm_bytes:
            return []
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        results: list[VADFrameResult] = []
        step = self.frame_samples
        for offset in range(0, len(samples), step):
            chunk = samples[offset : offset + step]
            if len(chunk) < step:
                chunk = np.pad(chunk, (0, step - len(chunk)))
            results.append(self.process_frame(chunk))
        return results
