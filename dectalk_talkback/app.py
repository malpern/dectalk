import asyncio
import os
import signal
from colorama import Fore, Style, init as colorama_init
import threading, time
import sounddevice as sd

from .config import get_settings
from .audio import MicVAD, AudioConfig
from .openai_clients import OpenAIClients
from .tts_dectalk import DectalkTTS
from .conductor import Conductor


def main():
    colorama_init()
    settings = get_settings()
    print(Fore.CYAN + "DECtalk Talkback — multi‑agent conversation" + Style.RESET_ALL)
    print("Press Ctrl+C to exit. Start speaking any time to barge‑in.")

    oa = OpenAIClients(api_key=settings.openai_api_key,
                       chat_model=settings.openai_model_chat,
                       stt_model=settings.openai_model_stt)
    tts = DectalkTTS(settings.dectalk_say_path, settings.dectalk_prefix)
    # Simple status printer
    suppress_thread = None
    suppress_lock = threading.Lock()

    def status_cb(phase: str, data: dict):
        if phase == "capturing":
            print(Fore.YELLOW + "[capturing…]" + Style.RESET_ALL)
        elif phase == "transcribing":
            print(Fore.BLUE + "[transcribing…]" + Style.RESET_ALL)
        elif phase == "thinking":
            who = data.get("speaker", "agent")
            print(Fore.MAGENTA + f"[thinking: {who}]" + Style.RESET_ALL)
        elif phase == "speaking":
            who = data.get("speaker", "agent")
            print(Fore.GREEN + f"[speaking: {who}]" + Style.RESET_ALL)
            # Suppress VAD WHILE TTS is playing to avoid transcribing
            # DECtalk output. Extend suppression repeatedly until stop.
            if os.getenv("DECTALK_TALKBACK_SUPPRESS_WHILE_TTS", "1") != "0":
                def _loop_extend():
                    while cond.tts.is_playing():
                        try:
                            mic.pause()
                            mic.flush()
                        except Exception:
                            pass
                        mic.suppress_for(0.6)
                        time.sleep(0.3)
                # restart suppressor thread
                nonlocal suppress_thread
                with suppress_lock:
                    if suppress_thread and suppress_thread.is_alive():
                        # Let existing loop continue
                        pass
                    else:
                        suppress_thread = threading.Thread(target=_loop_extend, daemon=True)
                        suppress_thread.start()
        elif phase == "listening":
            print(Fore.CYAN + "[listening]" + Style.RESET_ALL)
            try:
                mic.flush()
                time.sleep(0.05)
                mic.resume()
            except Exception:
                pass

    cond = Conductor(oa, tts, settings, status_cb=status_cb)

    # Mic + VAD
    cfg = AudioConfig(sample_rate=settings.sample_rate,
                      frame_ms=settings.frame_ms,
                      vad_aggressiveness=settings.vad_aggressiveness)

    # Optional explicit input device: index or name
    dev_env = os.getenv("DECTALK_TALKBACK_DEVICE", "").strip()
    device: object | None
    if dev_env:
        try:
            device = int(dev_env)
        except ValueError:
            device = dev_env  # pass name through
    else:
        device = None

    # Resolve friendly device name for display
    dev_label = None
    try:
        if isinstance(device, int):
            dev_label = sd.query_devices(device)["name"]
        elif isinstance(device, str):
            dev_label = device
        else:
            i, _o = sd.default.device
            dev_label = sd.query_devices(i)["name"]
    except Exception:
        pass

    mic = MicVAD(
        config=cfg,
        on_utterance=cond.on_user_audio,
        on_start_speech=None,  # no barge‑in for now
        device=device,
    )

    def handle_sigint(sig, frame):  # type: ignore[no-redef]
        mic.stop()
        tts.stop()
        raise SystemExit

    signal.signal(signal.SIGINT, handle_sigint)

    # Start mic disabled to avoid capturing opener speech
    mic.start()
    try:
        mic.force_end(); mic.pause(); mic.flush()
    except Exception:
        pass

    # Open with a random agent greeting
    cond.random_opener()

    # After opener playback ends, enable listening
    def _enable_after_opener():
        while tts and tts.is_playing():
            time.sleep(0.05)
        try:
            mic.flush()
            time.sleep(0.05)
            mic.resume()
        except Exception:
            pass
        status_cb("listening", {})

    threading.Thread(target=_enable_after_opener, daemon=True).start()
    if dev_label:
        print(Fore.CYAN + f"[listening on: {dev_label}]" + Style.RESET_ALL)
    # Idle loop — everything else is threads/callbacks
    try:
        while True:
            signal.pause()
    except AttributeError:
        # signal.pause not available (e.g., on Windows); fall back
        import time
        while True:
            time.sleep(1)


if __name__ == "__main__":
    main()
