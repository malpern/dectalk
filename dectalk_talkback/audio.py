import queue
import threading
import os
import numpy as np
import sounddevice as sd
import webrtcvad
from dataclasses import dataclass
from typing import Callable, Optional
import time
import time
from .logger import get_logger, write_bytes


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    frame_ms: int = 20  # 10, 20, or 30
    vad_aggressiveness: int = 2


class MicVAD:
    """Continuously captures audio, pushes voiced segments to a callback.

    Barge‑in signal can be implemented by calling `on_start_speech` when VAD transitions
    from silence to speech.
    """

    def __init__(self, config: AudioConfig,
                 on_utterance: Callable[[bytes], None],
                 on_start_speech: Optional[Callable[[], None]] = None,
                 device: Optional[object] = None,
                 on_level: Optional[Callable[[float], None]] = None):
        self.cfg = config
        self.on_utt = on_utterance
        self.on_start = on_start_speech
        self.device = device
        self.on_level = on_level

        self.vad = webrtcvad.Vad(self.cfg.vad_aggressiveness)
        self.frame_len = int(self.cfg.sample_rate * self.cfg.frame_ms / 1000)
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._suppress_until = 0.0
        self._last_level_t = 0.0
        self._enabled = True
        self._stream: Optional[sd.InputStream] = None
        self._force_end = False
        self._debug = os.getenv("DECTALK_TALKBACK_DEBUG", "").strip() != ""
        # PTT session capture (bypass VAD when active)
        self._session_active = False
        self._session_buf = bytearray()
        self._session_started_ts = 0.0
        self._log = get_logger("audio")

    def set_enabled(self, on: bool):
        self._enabled = bool(on)

    def suppress_for(self, seconds: float):
        """Temporarily ignore mic input (to avoid barge‑in on our own TTS).
        """
        self._suppress_until = max(self._suppress_until, time.time() + max(0.0, seconds))

    def _callback(self, indata, frames, time, status):  # type: ignore[no-redef]
        if status:
            # Buffer even on overflow; we'll do VAD in thread
            pass
        self._q.put(indata.copy())

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._log.info("mic thread started (sr=%d, frame_ms=%d, vad=%d, device=%s)",
                       self.cfg.sample_rate, self.cfg.frame_ms, self.cfg.vad_aggressiveness, str(self.device))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        self._thread = None
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass
        self._stream = None

    def _run(self):
        blocksize = self.frame_len
        self._stream = sd.InputStream(
            samplerate=self.cfg.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=blocksize,
            callback=self._callback,
            device=self.device,
        )
        try:
            self._stream.start()
        except Exception:
            pass
        self._log.info("input stream started")
        # Simple VAD ring buffer
        voiced = False
        buf = bytearray()
        silence_frames = 0
        min_voiced_frames = int(300 / self.cfg.frame_ms)  # >=300ms to accept
        voiced_frames = 0

        while not self._stop.is_set():
                # If a force-end was requested (e.g., PTT toggled off),
                # finalize any current utterance immediately (even if short).
                if self._force_end:
                    if len(buf) > 0:
                        try:
                            if self._debug:
                                print(f"[audio] force_end delivering {len(buf)} bytes")
                            self.on_utt(bytes(buf))
                        except Exception:
                            pass
                    buf.clear()
                    voiced = False
                    silence_frames = 0
                    voiced_frames = 0
                    self._force_end = False
                try:
                    chunk = self._q.get(timeout=0.1)
                except queue.Empty:
                    continue
                pcm = chunk.tobytes()
                # Skip processing during suppression window or when PTT disabled
                if (time.time() < self._suppress_until) or (not self._enabled):
                    # Still emit a near-zero level for visual continuity
                    if self.on_level and (time.time() - self._last_level_t) > 0.08:
                        self._last_level_t = time.time()
                        try:
                            self.on_level(0.01)
                        except Exception:
                            pass
                    continue
                # Emit mic level (RMS scaled) at ~12 Hz
                if self.on_level and (time.time() - self._last_level_t) > 0.08:
                    self._last_level_t = time.time()
                    try:
                        arr = np.frombuffer(pcm, dtype=np.int16)
                        rms = float(np.sqrt(np.mean(np.square(arr.astype(np.float32)))))
                        # Normalize to 0..1 roughly (int16 max 32768)
                        level = max(0.0, min(1.0, rms / 8000.0))
                        self.on_level(level)
                    except Exception:
                        pass
                # If session capture is active, just accumulate and continue
                if self._session_active:
                    self._session_buf.extend(pcm)
                    if len(self._session_buf) % (self.frame_len * 20) == 0:
                        self._log.debug("session bytes=%d", len(self._session_buf))
                    continue

                is_speech = self.vad.is_speech(pcm, self.cfg.sample_rate)

                if is_speech:
                    if not voiced:
                        if self.on_start:
                            self.on_start()
                        voiced = True
                        voiced_frames = 0
                        buf.clear()
                    buf.extend(pcm)
                    voiced_frames += 1
                    silence_frames = 0
                else:
                    if voiced:
                        silence_frames += 1
                        # Consider utterance ended after ~400ms silence
                        if silence_frames * self.cfg.frame_ms >= 400 and voiced_frames >= min_voiced_frames:
                            if self._debug:
                                print(f"[audio] vad-end delivering {len(buf)} bytes, frames={voiced_frames}")
                            self.on_utt(bytes(buf))
                            buf.clear()
                            voiced = False
                    # else: remain idle

        # Clean up stream on exit
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass
        self._stream = None
        self._log.info("input stream closed")

    def pause(self):
        """Hard pause the input stream (no frames delivered)."""
        try:
            self._enabled = False
            # Request end of current utterance
            self._force_end = True
            if self._stream is not None:
                self._stream.stop()
        except Exception:
            pass
        self._log.info("mic paused")

    def resume(self):
        """Resume the input stream and enable frames."""
        try:
            if self._stream is not None:
                self._stream.start()
            self._enabled = True
        except Exception:
            pass
        self._log.info("mic resumed")

    def flush(self):
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except Exception:
            pass

    def force_end(self):
        """Signal VAD loop to finalize current utterance if any."""
        self._force_end = True

    # Session capture API (used by PTT toggle)
    def session_start(self):
        self._session_active = True
        self._session_buf.clear()
        self._session_started_ts = time.time()
        self._log.info("session_start")

    def session_stop(self):
        if self._session_active:
            # Pad too-short captures to avoid STT min-length errors (~0.1s)
            min_sec = 0.12
            min_bytes = int(self.cfg.sample_rate * min_sec) * 2  # int16 mono
            if len(self._session_buf) < min_bytes:
                pad = bytes(min_bytes - len(self._session_buf))
                self._session_buf.extend(pad)
            self._log.info("session_stop deliver bytes=%d", len(self._session_buf))
            try:
                self.on_utt(bytes(self._session_buf))
            except Exception:
                self._log.exception("on_utt in session_stop failed")
        else:
            self._log.warning("session_stop with no active session")
        self._session_active = False
        self._session_buf.clear()
