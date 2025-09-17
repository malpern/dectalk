import os
import sys
import time
import subprocess
from typing import Optional

from colorama import Fore, Style, init as colorama_init
import sounddevice as sd

from .tts_dectalk import DectalkTTS
from .personas import persona_list
import random


def _print_header():
    print(Fore.CYAN + "DECtalk Talkback — Setup" + Style.RESET_ALL)
    print("This will:\n - list audio devices\n - trigger mic permission\n - play a short DECtalk test\n - optionally save your mic choice to .env\n")


def _detect_say() -> Optional[str]:
    candidates = [
        os.path.expanduser("~/.local/dectalk/say"),
        os.path.expanduser("~/opt/dectalk/say"),
        "/opt/dectalk/say",
    ]
    for p in candidates:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _choose_input_device() -> Optional[object]:
    print(Fore.YELLOW + "Audio devices:" + Style.RESET_ALL)
    devices = sd.query_devices()
    default_in, default_out = sd.default.device
    chosen: Optional[object] = None
    mic_indices = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            mic_indices.append(i)
            tag = "(default)" if i == default_in else ""
            print(f"  [{i}] MIC  - {d['name']} {tag}")
    print()

    try:
        raw = input(
            f"Select input device index (Enter for default {default_in}): ").strip()
    except (EOFError, KeyboardInterrupt):
        raw = ""
    if raw == "":
        chosen = default_in
    else:
        try:
            idx = int(raw)
            chosen = idx
        except ValueError:
            # Allow name selection
            chosen = raw

    # Try to open the stream once to trigger mic permission and validate
    print("Requesting microphone access…")
    try:
        with sd.InputStream(device=chosen, samplerate=16000, channels=1, dtype="int16") as s:
            time.sleep(0.25)
        print(Fore.GREEN + "Mic check OK" + Style.RESET_ALL)
    except Exception as e:
        print(Fore.RED + f"Mic check failed: {e}" + Style.RESET_ALL)
        print("Open System Settings → Privacy & Security → Microphone and enable your terminal app.")
    return chosen


def _test_output():
    print("Testing system output with a macOS chime…")
    try:
        subprocess.run(["afplay", "/System/Library/Sounds/Glass.aiff"], check=False)
    except Exception as e:
        print(Fore.RED + f"Output test failed: {e}" + Style.RESET_ALL)


def _wait_play(tts: DectalkTTS, timeout: float = 8.0) -> bool:
    deadline = time.time() + timeout
    while tts.is_playing() and time.time() < deadline:
        time.sleep(0.05)
    if tts.is_playing():
        print(Fore.RED + "Audio playback did not finish before timeout; continuing." + Style.RESET_ALL)
        return False
    return True


def _voice_cycle(tts: DectalkTTS):
    print("Voice check: each persona will say a catch phrase…")
    voices = persona_list()
    random.shuffle(voices)
    for p in voices:
        phrase = random.choice(p.catchphrases)
        line = f"{phrase}"
        print(f"  - {p.name}")
        try:
            tts.speak(line, speaker=p.voice_id, rate=170, volume=95, playback_mode="wav")
            _wait_play(tts, timeout=7.0)
        except Exception as e:
            print(Fore.RED + f"  {p.name} failed: {e}" + Style.RESET_ALL)


def _test_dectalk(say_path: str, install_prefix: str):
    tts = DectalkTTS(say_path, install_prefix)
    # Voice cycle first
    _voice_cycle(tts)
    # Then a short generic line
    print("Testing DECtalk playback…")
    tts.speak("DECtalk setup test. Hello from DECtalk.", speaker=0, rate=180, volume=100, playback_mode="wav")
    _wait_play(tts, timeout=8.0)
    print(Fore.GREEN + "DECtalk playback OK" + Style.RESET_ALL)


def _maybe_write_env(chosen):
    try:
        ans = input("Save this mic as default in dectalk_talkback/.env? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = "n"
    if ans != "y":
        return
    env_path = os.path.join(os.getcwd(), "dectalk_talkback", ".env")
    os.makedirs(os.path.dirname(env_path), exist_ok=True)
    line = f"DECTALK_TALKBACK_DEVICE={chosen}\n"
    # Preserve existing content if any
    try:
        if os.path.exists(env_path):
            with open(env_path, "a", encoding="utf-8") as f:
                f.write(line)
        else:
            with open(env_path, "w", encoding="utf-8") as f:
                f.write(line)
        print(Fore.GREEN + f"Saved to {env_path}" + Style.RESET_ALL)
    except Exception as e:
        print(Fore.RED + f"Failed to write {env_path}: {e}" + Style.RESET_ALL)


def main():
    colorama_init()
    _print_header()

    say_path = _detect_say()
    if not say_path:
        print(Fore.RED + "Could not find DECtalk 'say' binary. Expected at ~/.local/dectalk/say." + Style.RESET_ALL)
        print("Please run the DECtalk build/install steps first.")
        sys.exit(1)
    install_prefix = os.path.dirname(say_path)
    print(f"Using say at: {say_path}")

    # Enable debug logging for synth/play so we can diagnose issues
    os.environ.setdefault("DECTALK_TALKBACK_DEBUG", "1")
    os.environ.setdefault("DECTALK_TALKBACK_AFPLAY_VOL", "1.0")
    os.environ.setdefault("DECTALK_TALKBACK_SYNTH_TIMEOUT", "10")

    # Run voice test up front
    _test_dectalk(say_path, install_prefix)

    # Then choose mic and test IO paths
    chosen = _choose_input_device()
    _test_output()
    _maybe_write_env(chosen)

    print()
    print("Setup complete. To run the app:")
    print("  source .venv/bin/activate")
    print("  export OPENAI_API_KEY=sk-…")
    print("  python -m dectalk_talkback.app")


if __name__ == "__main__":
    main()
