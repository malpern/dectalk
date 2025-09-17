import random
import time
import threading
from typing import List, Dict, Callable, Optional
import os

from .personas import Persona, persona_list
from .openai_clients import OpenAIClients, wav_bytes_from_pcm16
from .tts_dectalk import DectalkTTS
from .transcript import Transcript
import difflib
from .logger import get_logger, write_bytes


class Conductor:
    def __init__(self, oa: OpenAIClients, tts: DectalkTTS, settings,
                 status_cb: Optional[Callable[[str, Dict], None]] = None):
        self.oa = oa
        self.tts = tts
        self.settings = settings
        self.personas: List[Persona] = persona_list()
        self.transcript = Transcript()
        self._lock = threading.Lock()
        self._last_agent = None  # type: ignore
        self.turns_since_invite = 0
        self._status_cb = status_cb
        self._log = get_logger("conductor")
        self._last_agent_text: str = ""
        # Light-holder state
        self.light_holder: Optional[Persona] = None
        self.light_ttl: int = 0
        self._next_take_line: bool = False

    def random_opener(self):
        p = random.choice(self.personas)
        self.light_holder = p
        self.light_ttl = random.randint(2, 4)
        self._next_take_line = False
        opener = p.opener or "Hello, who is there?"
        text = opener
        self._status("light", {"speaker": p.name, "ttl": self.light_ttl})
        self._status("speaking", {"speaker": p.name})
        self._speak_agent(p, text, prepend_take=False)

    def on_user_audio(self, pcm: bytes):
        # No barge‑in: do NOT stop current speech
        debug = os.getenv("DECTALK_TALKBACK_DEBUG", "").strip() != ""
        if debug:
            print(f"[conductor] received audio len={len(pcm)} bytes")
        # Dump last capture to a temp wav for inspection
        wav = wav_bytes_from_pcm16(pcm, self.settings.sample_rate)
        try:
            dump_path = os.path.join(os.getcwd(), "logs", "last.wav")
            write_bytes(dump_path, wav)
            self._status("audio", {"bytes": len(pcm), "wav": dump_path})
            self._log.info("audio received bytes=%d saved=%s", len(pcm), dump_path)
        except Exception:
            self._log.exception("saving last.wav failed")
        self._status("transcribing", {})
        try:
            text = self.oa.transcribe(wav).strip()
            if debug:
                print(f"[conductor] transcript='{text}'")
            # Fallback to whisper-1 if empty and fallback enabled
            if not text and os.getenv("DECTALK_TALKBACK_STT_FALLBACK", "1") != "0":
                t2 = self.oa.transcribe_with(os.getenv("DECTALK_TALKBACK_FALLBACK_MODEL", "whisper-1"), wav).strip()
                if debug:
                    print(f"[conductor] fallback transcript='{t2}'")
                text = t2
        except Exception as e:
            print(f"[error] transcription failed: {e}")
            self._log.exception("transcription failed")
            self._status("listening", {})
            return
        if not text:
            # Replace placeholder with a gentle note so the UI doesn't get stuck
            self.transcript.add("user", "(no speech detected)")
            self._status("listening", {})
            return
        # Ignore echo if STT matches recent agent speech (prevents feedback loops)
        if os.environ.get("DECTALK_TALKBACK_IGNORE_AGENT_ECHO", "1") != "0":
            try:
                a = (self._last_agent_text or "").lower().strip()
                u = text.lower().strip()
                # quick filters: substring or high similarity
                if u and a and (u in a or a in u or difflib.SequenceMatcher(None, a, u).ratio() > 0.92):
                    print("[info] ignored suspected echo of agent speech")
                    self._status("listening", {})
                    return
            except Exception:
                pass
        self.transcript.add("user", text)
        print(f"You: {text}")
        # Only the current light-holder replies (no other interjections)
        holder = self.light_holder or self._choose_responder(text)
        self.light_holder = holder
        self._status("thinking", {"speaker": holder.name})
        reply = self.oa.respond(holder.system_prompt, self.transcript.as_messages(), self.settings.max_agent_chars)
        # If a switch will occur after this reply, append a losing-the-light line
        switching = (self.light_ttl <= 1)
        if switching:
            lose = holder.lose_line or "Light's slipping—your turn."
            reply = f"{reply}\n\n{lose}"
        self._status("speaking", {"speaker": holder.name})
        self._speak_agent(holder, reply, prepend_take=self._next_take_line)
        # Update TTL and maybe preselect the next holder (they speak on the next user turn)
        if switching:
            self.light_holder = self._choose_next_holder(holder, text)
            self._next_take_line = True
            self._status("light", {"speaker": self.light_holder.name if self.light_holder else holder.name, "ttl": self.light_ttl})
        else:
            self.light_ttl -= 1
            self._next_take_line = False
            self._status("light", {"speaker": holder.name, "ttl": self.light_ttl})
        self._status("listening", {})

    def barge_in(self):
        # Called by MicVAD when voice starts
        self.tts.stop()
        self._status("capturing", {})

    def _choose_responder(self, last_user_text: str) -> Persona:
        # Simple policy: avoid immediate repeat of last agent; bias to Paul when unknown
        choices = [p for p in self.personas if p != self._last_agent]
        if not choices:
            choices = self.personas
        # Light keyword bias example could be added here
        return random.choice(choices)

    def _choose_next_holder(self, current: Persona, last_user_text: str) -> Persona:
        others = [p for p in self.personas if p != current]
        nxt = random.choice(others) if others else current
        self.light_ttl = random.randint(2, 4)
        return nxt

    def _speak_agent(self, persona: Persona, text: str, prepend_take: bool = False):
        with self._lock:
            self._last_agent = persona
        speaker_label = f"agent:{persona.name}"
        # Strip self-introduction by name if present
        text = self._strip_self_name(persona, text)
        if prepend_take:
            take = persona.take_line or "I'm taking the light."
            text = f"{take} {text}"
        self.transcript.add(speaker_label, text)
        print(f"{persona.name}: {text}")
        # Record last agent speech immediately for echo filtering
        self._last_agent_text = text
        # If another utterance is currently speaking, wait until it finishes
        # to avoid barge‑in.
        while self.tts.is_playing():
            time.sleep(0.05)
        # Settings for rate/volume come from config
        try:
            self.tts.speak(text, speaker=persona.voice_id,
                           rate=self.settings.speak_rate,
                           volume=self.settings.speak_volume,
                           lang="us",
                           playback_mode=self.settings.playback_mode)
        except Exception as e:
            print(f"[error] TTS failed for {persona.name}: {e}")

    def _status(self, phase: str, data: Dict):
        if self._status_cb:
            try:
                self._status_cb(phase, data)
            except Exception:
                pass

    @staticmethod
    def _strip_self_name(persona: Persona, text: str) -> str:
        import re
        if not text:
            return text
        name = re.escape(persona.name)
        # Remove leading forms like "I'm Paul,", "I am Paul.", "This is Paul -"
        text = re.sub(rf"^\s*(i\s*am|i'?m|this\s+is)\s+{name}\s*[:,.!\-–—]*\s*", "", text, flags=re.IGNORECASE)
        # Remove leading "Paul:" / "Paul -" / "Paul —" labels that the model may add
        text = re.sub(rf"^\s*{name}\s*[:\-–—]\s*", "", text, flags=re.IGNORECASE)
        # Remove leading "Agent Paul:" or "agent: Paul" variants
        text = re.sub(rf"^\s*agent\s*[:\-]?\s*{name}\s*[:\-–—]?\s*", "", text, flags=re.IGNORECASE)
        return text.strip()
