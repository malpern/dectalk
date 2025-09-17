from __future__ import annotations

import os
import threading
from typing import Optional
import asyncio

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static, Header, Footer, ProgressBar
from textual.reactive import reactive
from textual.message import Message
from textual import events
import subprocess, shutil
from datetime import datetime
from .logger import get_logger
from .logger import get_logger

from .config import get_settings
from .openai_clients import OpenAIClients
from .tts_dectalk import DectalkTTS
from .conductor import Conductor
from .audio import MicVAD, AudioConfig
from .transcript import Transcript, Turn


CRT_ORANGE = "#ffb86c"


class StatusMsg(Message):
    def __init__(self, phase: str, data: dict):
        self.phase = phase
        self.data = data
        super().__init__()


class TranscriptMsg(Message):
    def __init__(self, turn: Turn):
        self.turn = turn
        super().__init__()


class TalkbackTUI(App):
    CSS = f"""
    Screen {{ background: #0c0c0c; color: {CRT_ORANGE}; }}
    #title {{ content-align: center middle; height: 3; text-style: bold; }}
    #status {{ height: 3; }}
    #meter {{ height: 3; }}
    #transcript {{ border: tall {CRT_ORANGE}; padding: 1 1; }}
    ProgressBar > .bar {{ background: {CRT_ORANGE}; }}
    #mic_label {{ padding: 0 2; height: 3; content-align: center middle; }}
    .mic-on {{ background: {CRT_ORANGE}; color: #111111; text-style: bold; }}
    .mic-off {{ color: {CRT_ORANGE}; text-style: dim; }}
    """

    phase: reactive[str] = reactive("idle")
    who: reactive[str] = reactive("")
    level: reactive[float] = reactive(0.0)
    _last_speaker: str = ""
    # transcript assembly helpers (defaults ensured again in on_mount)
    _transcript_text: str = ""
    _pending_user: bool = False
    _pending_line: str | None = None
    _suppress_agent_name_once: bool = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Static(" DECtalk Talkback ", id="title")
        with Horizontal(id="status"):
            self.status = Static("[idle]", id="status_text")
            self.meter = ProgressBar(id="meter", show_eta=False)
            self.mic_label = Static("MIC: OFF", id="mic_label")
            yield self.status
            yield self.meter
            yield self.mic_label
        with Vertical():
            self.transcript = Static("", id="transcript")
            yield self.transcript
        yield Footer()

    def on_mount(self) -> None:
        self.meter.update(total=100)
        self.meter.progress = 0
        self._start_backend()
        # PTT defaults to ON unless explicitly disabled (toggle mode)
        self.ptt_mode = os.getenv("DECTALK_TALKBACK_PTT", "1") != "0"
        self._ptt_on = False
        self._log = get_logger("ui")
        # Ensure transcript state exists even if class attrs were not bound
        self._transcript_text = ""
        self._pending_user = False
        self._pending_line = None
        self._suppress_agent_name_once = False
        if self.ptt_mode:
            self.status.update("[idle | MIC OFF — tap SPACE to talk]")
            self.mic_label.update("MIC: OFF")
            self.mic_label.remove_class("mic-on")
            self.mic_label.add_class("mic-off")
        self._log = get_logger("ui")

    def watch_phase(self, phase: str) -> None:
        label = phase
        if self.who:
            label += f" : {self.who}"
        self.status.update(f"[{label}]")

    def watch_level(self, level: float) -> None:
        pct = int(max(0, min(100, level * 100)))
        self.meter.progress = pct

    def _start_backend(self) -> None:
        settings = get_settings()
        oa = OpenAIClients(api_key=settings.openai_api_key,
                           chat_model=settings.openai_model_chat,
                           stt_model=settings.openai_model_stt)
        tts = DectalkTTS(settings.dectalk_say_path, settings.dectalk_prefix)

        def status_cb(phase: str, data: dict):
            who = data.get("speaker", "")
            # Manage capture state AND UI from the UI thread
            def _call():
                if phase == "speaking":
                    # Force mic off during TTS
                    try:
                        self.mic.force_end(); self.mic.pause(); self.mic.flush()
                    except Exception:
                        pass
                elif phase == "listening":
                    # Only resume mic if PTT is enabled AND currently on; or PTT disabled
                    try:
                        self.mic.flush()
                        if not self.ptt_mode or self._ptt_on:
                            self.mic.resume()
                    except Exception:
                        pass
                self._post_status(phase, who)
            self.call_from_thread(_call)

        def on_turn(turn: Turn):
            self.post_message(TranscriptMsg(turn))

        # transcript with UI callback
        self.transcript_model = Transcript(on_add=on_turn)

        self.cond = Conductor(oa, tts, settings, status_cb=status_cb)

        # audio with level callback
        cfg = AudioConfig(sample_rate=settings.sample_rate,
                          frame_ms=settings.frame_ms,
                          vad_aggressiveness=settings.vad_aggressiveness)
        dev_env = os.getenv("DECTALK_TALKBACK_DEVICE", "").strip()
        device: object | None
        if dev_env:
            try:
                device = int(dev_env)
            except ValueError:
                device = dev_env
        else:
            device = None

        self.mic = MicVAD(config=cfg,
                          on_utterance=self.cond.on_user_audio,
                          on_start_speech=None,
                          device=device,
                          on_level=lambda x: self.call_from_thread(self._set_level, x))

        # Start everything in a worker thread to avoid blocking the UI
        def worker():
            self.cond.transcript = self.transcript_model
            # Start mic disabled to avoid capturing opener
            self.mic.start()
            try:
                self.mic.pause()
                self.mic.flush()
            except Exception:
                pass
            self.cond.random_opener()
            # Re-enable after opener playback ends
            while self.cond.tts.is_playing():
                import time as _t
                _t.sleep(0.05)
            try:
                self.mic.flush()
                if self.ptt_mode:
                    # Keep OFF until user toggles on
                    self._ptt_on = False
                else:
                    self.mic.resume(); self._ptt_on = True
            except Exception:
                pass
            self.post_message(StatusMsg("listening", {}))

        threading.Thread(target=worker, daemon=True).start()

    def _post_status(self, phase: str, who: str):
        self.who = who
        self.phase = phase

        # Update title with current light-holder and TTL if provided
        if phase == "light":
            try:
                ttl = self.cond.light_ttl
                holder = self.cond.light_holder.name if self.cond.light_holder else who
                self.query_one("#title", Static).update(f" IN THE LIGHT: {holder}  (TTL {ttl}) ")
            except Exception:
                pass
            # Show label for first agent line; do not hide
            self._suppress_agent_name_once = False
        elif phase == "speaking":
            # Always hold mic OFF while speaking
            self._stop_spinner()
            self._ptt_on = False
            self.mic_label.update("MIC: OFF")
            self.mic_label.remove_class("mic-on")
            self.mic_label.add_class("mic-off")
            self.status.update(f"[speaking: {who}]")
        elif phase == "transcribing":
            # Show spinner clearly during STT processing
            self._start_spinner("Thinking…")
        elif phase == "listening":
            self._stop_spinner()
            if self.ptt_mode:
                self.mic_label.update("MIC: OFF")
                self.mic_label.remove_class("mic-on")
                self.mic_label.add_class("mic-off")
                self.status.update("[idle | MIC OFF — tap SPACE to talk]")
            else:
                self.mic_label.update("MIC: ON")
                self.mic_label.remove_class("mic-off")
                self.mic_label.add_class("mic-on")
                self.status.update("[listening]")
        elif phase == "audio":
            try:
                n = data.get("bytes", 0)
                # Insert a placeholder line; will be replaced by the real user turn
                # 12-hour time without brackets
                try:
                    hhmm = datetime.now().strftime("%-I:%M")
                except Exception:
                    hhmm = datetime.now().strftime("%I:%M").lstrip("0")
                placeholder = f"{hhmm} [#00d0ff]You[/]: (transcribing…)\n"
                old = getattr(self, "_transcript_text", "")
                self._transcript_text = (old or "") + placeholder
                self.transcript.update(self._transcript_text)
                self._pending_user = True
                self._pending_line = placeholder
                self._start_spinner("Thinking…")
            except Exception:
                self._start_spinner("Thinking…")

    def _set_level(self, x: float):
        self.level = x

    def on_transcript_msg(self, msg: TranscriptMsg) -> None:
        t = msg.turn
        old = getattr(self, "_transcript_text", "")
        # Format time to HH:MM (12-hour, no brackets)
        ts = t.ts
        try:
            dt = datetime.fromisoformat(ts)
            try:
                hhmm = dt.strftime("%-I:%M")
            except Exception:
                hhmm = dt.strftime("%I:%M").lstrip("0") or dt.strftime("%I:%M")
        except Exception:
            raw = ts[11:16] if len(ts) >= 16 else ts
            try:
                h, m = raw.split(":", 1)
                h_i = int(h)
                h12 = h_i % 12 or 12
                hhmm = f"{h12}:{m}"
            except Exception:
                hhmm = raw
        # Derive display name and color
        name = t.speaker
        if name.startswith("agent:"):
            name = name.split(":", 1)[1]
        elif name == "user":
            name = "You"
        color = self._color_for(name)
        # If we had a pending user placeholder, replace it
        content = (old or "")
        if name == "You" and self._pending_user and self._pending_line and self._pending_line in content:
            final_line = f"{hhmm} [#{color}]{name}[/]: {t.text}\n"
            content = content.replace(self._pending_line, final_line)
            self._pending_user = False
            self._pending_line = None
            self._last_speaker = name
            self._transcript_text = content
            self.transcript.update(self._transcript_text)
            return
        # Otherwise append normally, without repeating the name
        if name == self._last_speaker:
            line = f"{hhmm} {t.text}\n"
        else:
            line = f"{hhmm} [#{color}]{name}[/]: {t.text}\n"
            self._last_speaker = name
        self._transcript_text = content + line
        self.transcript.update(self._transcript_text)

    def _color_for(self, name: str) -> str:
        # Hex (without #) for rich style [#RRGGBB]
        palette = {
            "You": "00d0ff",
            "Paul": "ffd166",
            "Betty": "ff8fa3",
            "Harry": "fca311",
            "Frank": "f77f00",
            "Dennis": "9b5de5",
            "Kit": "00bbf9",
            "Ursula": "2ec4b6",
            "Rita": "ff006e",
            "Wendy": "8338ec",
        }
        return palette.get(name, "ffb86c")

    async def on_key(self, event: events.Key) -> None:
        if event.key == "q":
            self.exit()
        elif event.key == "space" and self.ptt_mode and not getattr(event, "is_repeat", False):
            # TAP-TO-TOGGLE PTT
            if not self._ptt_on:
                # Turn ON (start recording)
                self._ptt_on = True
                self._log.info("PTT ON")
                try:
                    self._beep()
                except Exception:
                    self._log.exception("beep failed")
                try:
                    self.mic.session_start()
                    self.mic.flush(); await asyncio.sleep(0.02)
                    self.mic.resume()
                except Exception:
                    self._log.exception("mic resume failed")
                self.status.update("[PTT ON — tap SPACE to stop]")
                self.mic_label.update("MIC: ON")
                self.mic_label.remove_class("mic-off"); self.mic_label.add_class("mic-on")
            else:
                # Turn OFF (stop and transcribe)
                self._ptt_on = False
                self._log.info("PTT OFF")
                hhmm = datetime.now().strftime("%I:%M").lstrip("0")
                placeholder = f"{hhmm} [#00d0ff]You[/]: (transcribing…)\n"
                self._transcript_text = (self._transcript_text or "") + placeholder
                self.transcript.update(self._transcript_text)
                self._pending_user = True
                self._pending_line = placeholder
                self._start_spinner("Thinking…")
                try:
                    self.mic.session_stop()
                except Exception:
                    self._log.exception("session_stop failed")
                try:
                    self.mic.force_end(); self.mic.pause(); self.mic.flush()
                except Exception:
                    self._log.exception("mic pause/flush failed")
                self.mic_label.update("MIC: OFF")
                self.mic_label.remove_class("mic-on"); self.mic_label.add_class("mic-off")

    async def on_key_up(self, event: events.KeyUp) -> None:  # type: ignore[override]
        if event.key == "space" and self.ptt_mode:
            # Key up stops capture and triggers transcription placeholder
            if self._ptt_on:
                self._ptt_on = False
                self._log.info("PTT UP (stop recording)")
                try:
                    self.mic.session_stop()
                except Exception:
                    self._log.exception("session_stop failed")
                try:
                    self.mic.force_end(); self.mic.pause(); self.mic.flush()
                except Exception:
                    self._log.exception("mic pause/flush failed")
                # Insert placeholder immediately
                hhmm = datetime.now().strftime("%H:%M")
                placeholder = f"[{hhmm}] [#00d0ff]You[/]: (transcribing…)\n"
                self._transcript_text = (self._transcript_text or "") + placeholder
                self.transcript.update(self._transcript_text)
                self._pending_user = True
                self._pending_line = placeholder
                self.status.update("[transcribing…]")
                self.mic_label.update("MIC: OFF")
                self.mic_label.remove_class("mic-on")
                self.mic_label.add_class("mic-off")
            # let event propagate normally

    def _beep(self) -> None:
        """Play a short OS beep without blocking the UI."""
        if os.getenv("DECTALK_TALKBACK_BEEP", "1") == "0":
            return
        path = os.getenv("DECTALK_TALKBACK_BEEP_PATH", "/System/Library/Sounds/Pop.aiff")
        vol = os.getenv("DECTALK_TALKBACK_BEEP_VOL", "0.5")
        if shutil.which("afplay") and os.path.exists(path):
            try:
                subprocess.Popen(["afplay", "-v", vol, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except Exception:
                pass
        # Fallback to terminal bell
        try:
            print("\a", end="", flush=True)
        except Exception:
            pass

    # Spinner helpers for immediate feedback
    def _start_spinner(self, label: str = "Thinking…") -> None:
        self._stop_spinner()
        async def spin(token):
            chars = ['\\\\', '|', '/', '-']
            i = 0
            try:
                while self._spinner_task is token:
                    self.status.update(f"{label} {chars[i % 4]}")
                    i += 1
                    await asyncio.sleep(0.12)
            except Exception:
                pass
        token = object()
        self._spinner_task = token
        asyncio.create_task(spin(token))

    def _stop_spinner(self) -> None:
        self._spinner_task = None


def main():
    app = TalkbackTUI()
    app.run()


if __name__ == "__main__":
    main()
