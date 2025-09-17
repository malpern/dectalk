import os
import tempfile
import signal
import subprocess
from threading import RLock
from typing import Optional
import re
from .logger import get_logger


class DectalkTTS:
    def __init__(self, say_path: str, install_prefix: str):
        self.say_path = say_path
        self.install_prefix = install_prefix
        self._proc: Optional[subprocess.Popen] = None
        self._lock = RLock()
        self._log = get_logger("tts")

    def speak(self, text: str, speaker: int = 0, rate: int = 180, volume: int = 90, lang: str = "us",
              playback_mode: str = "wav"):
        env = os.environ.copy()
        env.setdefault("DECTALK_INSTALL_PREFIX", self.install_prefix)
        debug = env.get("DECTALK_TALKBACK_DEBUG", "").strip() != ""

        # Sanitize text unless explicitly allowed to pass DECtalk commands
        if env.get("DECTALK_TALKBACK_ALLOW_INLINE_CMDS", "0") == "0":
            text = self._sanitize_text(text)

        with self._lock:
            self.stop()
            if playback_mode == "direct":
                cmd = [
                    self.say_path,
                    "-l", lang,
                    "-s", str(speaker),
                    "-r", str(rate),
                    "-v", str(volume),
                    "-a", text,
                ]
                self._log.info("say exec: %s", " ".join(cmd))
                self._proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                    cwd=os.path.dirname(self.say_path),
                )
            else:
                # Safer path: synthesize to temp wav and play with afplay
                tmp = tempfile.NamedTemporaryFile(prefix="dectalk_", suffix=".wav", delete=False)
                tmp_path = tmp.name
                tmp.close()
                say_cmd = [
                    self.say_path,
                    "-l", lang,
                    "-s", str(speaker),
                    "-r", str(rate),
                    "-v", str(volume),
                    "-fo", tmp_path,
                    "-a", text,
                ]
                # First synthesize
                self._log.info("say synth: %s -> %s", " ".join(say_cmd), tmp_path)
                try:
                    synth = subprocess.run(
                        say_cmd,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        cwd=os.path.dirname(self.say_path),
                        timeout=float(os.getenv("DECTALK_TALKBACK_SYNTH_TIMEOUT", "20")),
                    )
                except subprocess.TimeoutExpired:
                    self._log.error("DECtalk synthesis timed out")
                    raise RuntimeError("DECtalk synthesis timed out; try increasing DECTALK_TALKBACK_SYNTH_TIMEOUT")
                if synth.returncode != 0:
                    self._log.error("DECtalk synthesis failed: %s", synth.stderr.decode(errors='ignore')[:200])
                    raise RuntimeError(f"DECtalk synthesis failed: {synth.stderr.decode(errors='ignore')}")
                if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
                    self._log.error("DECtalk produced empty wav: %s", tmp_path)
                    raise RuntimeError("DECtalk produced no audio output file")
                # Then play
                af_vol = os.getenv("DECTALK_TALKBACK_AFPLAY_VOL", "1.0")
                play_cmd = ["afplay", "-v", af_vol, tmp_path]
                self._log.info("play: %s", " ".join(play_cmd))
                self._proc = subprocess.Popen(
                    play_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                self._log.debug("afplay pid=%s", self._proc.pid)

    def is_playing(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @staticmethod
    def _sanitize_text(s: str) -> str:
        """Remove DECtalk control sequences and normalize punctuation to avoid
        'command error in string value' while we stabilize basics.
        """
        if not s:
            return s
        # Strip DECtalk bracket commands like [:rate 200] or [:dv ...]
        s = re.sub(r"\[:[^\]]*\]", "", s)
        # Normalize fancy quotes/dashes
        s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
        s = s.replace("—", "-").replace("–", "-")
        # Collapse repeated spaces
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def stop(self):
        with self._lock:
            if self._proc and self._proc.poll() is None:
                # Kill the whole process group for fast barge‑in
                try:
                    os.killpg(self._proc.pid, signal.SIGTERM)
                except Exception:
                    pass
            self._proc = None
