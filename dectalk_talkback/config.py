import os
from dataclasses import dataclass
from typing import List

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass


@dataclass
class Settings:
    openai_api_key: str
    openai_model_chat: str = os.getenv("DECTALK_TALKBACK_CHAT_MODEL", "gpt-4o-mini")
    # Default to whisper-1 for robust WAV support; you can override via env
    openai_model_stt: str = os.getenv("DECTALK_TALKBACK_STT_MODEL", "whisper-1")
    # Audio
    sample_rate: int = int(os.getenv("DECTALK_TALKBACK_SR", "16000"))
    frame_ms: int = int(os.getenv("DECTALK_TALKBACK_FRAME_MS", "20"))
    vad_aggressiveness: int = int(os.getenv("DECTALK_TALKBACK_VAD", "2"))  # 0..3
    # DECtalk
    dectalk_say_path: str = os.getenv("DECTALK_SAY_PATH", os.path.expanduser("~/.local/dectalk/say"))
    dectalk_prefix: str = os.getenv("DECTALK_PREFIX", os.path.expanduser("~/.local/dectalk"))
    # Personas
    voices: List[int] = None  # filled in post-init
    # Conversation
    max_agent_chars: int = int(os.getenv("DECTALK_TALKBACK_MAX_CHARS", "300"))
    invite_every_n_turns: int = int(os.getenv("DECTALK_TALKBACK_INVITE_EVERY", "2"))
    speak_rate: int = int(os.getenv("DECTALK_TALKBACK_RATE", "180"))
    speak_volume: int = int(os.getenv("DECTALK_TALKBACK_VOLUME", "90"))
    speak_grace_sec: float = float(os.getenv("DECTALK_TALKBACK_SPEAK_GRACE", "0.9"))
    playback_mode: str = os.getenv("DECTALK_TALKBACK_PLAYBACK", "wav")  # direct|wav

    def __post_init__(self):
        if self.voices is None:
            # 0..8 valid speaking voices in this port
            self.voices = list(range(0, 9))


def get_settings() -> Settings:
    key = os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set. Export OPENAI_API_KEY or put it in .env")
    return Settings(openai_api_key=key)
