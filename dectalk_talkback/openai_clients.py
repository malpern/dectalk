from io import BytesIO
import wave
from typing import List, Dict, Any

from openai import OpenAI
from .logger import get_logger


def wav_bytes_from_pcm16(pcm: bytes, sample_rate: int) -> bytes:
    bio = BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return bio.getvalue()


class OpenAIClients:
    def __init__(self, api_key: str, chat_model: str, stt_model: str):
        self.client = OpenAI(api_key=api_key)
        self.chat_model = chat_model
        self.stt_model = stt_model
        self._log = get_logger("stt")

    def transcribe(self, wav_bytes: bytes) -> str:
        """Transcribe PCM16 (wrapped as WAV) to text.

        Uses response_format="text" for broad model compatibility, and
        gracefully handles different return shapes.
        """
        self._log.info("transcribe model=%s wav_bytes=%d", self.stt_model, len(wav_bytes))
        # Try primary model with explicit content type
        try:
            resp = self.client.audio.transcriptions.create(
                model=self.stt_model,
                file=("audio.wav", wav_bytes, "audio/wav"),
                response_format="text",
            )
            self._log.debug("transcribe resp=%s", str(resp)[:200])
            if isinstance(resp, str):
                return resp.strip()
            text = getattr(resp, "text", None)
            if text:
                return str(text).strip()
            try:
                return str(resp["text"]).strip()  # type: ignore[index]
            except Exception:
                return ""
        except Exception as e:
            self._log.exception("primary STT failed; falling back to whisper-1")
            # Fallback to whisper-1 robust path
            try:
                fb = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=("audio.wav", wav_bytes, "audio/wav"),
                    response_format="text",
                )
                if isinstance(fb, str):
                    return fb.strip()
                text = getattr(fb, "text", None)
                if text:
                    return str(text).strip()
                try:
                    return str(fb["text"]).strip()  # type: ignore[index]
                except Exception:
                    return ""
            except Exception:
                self._log.exception("fallback STT failed")
                return ""

    def transcribe_with(self, model: str, wav_bytes: bytes) -> str:
        self._log.info("fallback transcribe model=%s bytes=%d", model, len(wav_bytes))
        resp = self.client.audio.transcriptions.create(
            model=model,
            file=("audio.wav", wav_bytes),
            response_format="text",
        )
        self._log.debug("fallback resp=%s", str(resp)[:200])
        if isinstance(resp, str):
            return resp.strip()
        text = getattr(resp, "text", None)
        if text:
            return str(text).strip()
        try:
            return str(resp["text"]).strip()  # type: ignore[index]
        except Exception:
            return ""

    def respond(self, persona_prompt: str, transcript: List[Dict[str, str]], max_chars: int = 300) -> str:
        # Use Chat Completions with a DECtalk-aware system prompt so the model
        # can emit inline DECtalk control sequences for tone/rate/pitch/etc.
        messages = []
        system_rules = (
            "You are generating short, natural replies for a live spoken conversation. "
            "Output plain ASCII text only. Do NOT include any DECtalk in-line commands like [:rate], [:dv], [:name], [:phoneme], or bracketed codes. "
            "Do NOT introduce yourself by name (e.g., no 'I'm Paul'/'This is Paul'). The UI already shows the speaker label. "
            "No markup, no code blocks, no emojis unless explicitly asked. Keep 2–5 sentences, concrete and clear."
        )
        full_system = f"{system_rules}\n\nPersona:\n{persona_prompt}"
        messages.append({"role": "system", "content": full_system})
        # Append condensed transcript (speaker: text)
        for turn in transcript[-12:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "agent":
                messages.append({"role": "assistant", "content": content})
            else:
                messages.append({"role": "user", "content": content})

        r = self.client.chat.completions.create(
            model=self.chat_model,
            messages=messages,
            temperature=0.6,
            max_tokens=256,
        )
        text = (r.choices[0].message.content or "").strip()
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + "…"
        return text
