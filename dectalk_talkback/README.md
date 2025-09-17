DECtalk Talkback (Python)

Interactive multi‑agent conversation over DECtalk on macOS.

What it does
- On launch, a random DECtalk voice says: "Hello, who’s there?"
- Continuously listens on the system mic with VAD.
- Transcribes locally captured speech with OpenAI (streaming planned; chunked MVP).
- Routes replies through DECtalk TTS; supports barge‑in (kills speech on user talk).
- Multiple personas (one per DECtalk voice) can respond or interject.
- Prints a live transcript and saves JSONL logs per session.

Quick start
1) Requirements
   - macOS with DECtalk installed at `~/.local/dectalk` (from build step you ran)
   - Homebrew: `brew install portaudio`
   - Python 3.10+

2) Create a venv and install deps
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3) Set OpenAI key
```
export OPENAI_API_KEY=sk-...
```

4) Run
```
python -m dectalk_talkback.app
```

Setup helper (optional)
```
python -m dectalk_talkback.setup
```
This lists devices, triggers mic permission, plays a DECtalk test, and can save your mic selection to `dectalk_talkback/.env`.

Usage notes
- Barge‑in: start speaking at any time; DECtalk playback stops and the mic input is transcribed.
- Echo: for best results, use headphones to avoid echo triggering the VAD.
- Logs: `transcripts/<timestamp>.jsonl` and `transcripts/<timestamp>.txt`.

Limitations (MVP)
- STT is currently chunked after end‑of‑speech; streaming Realtime STT can be added next.
- Interrupting agents are rate‑limited to avoid chaos; tune in `personas.yaml`.
- No GUI yet; terminal transcript only.
