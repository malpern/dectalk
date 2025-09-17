from dataclasses import dataclass, asdict
from datetime import datetime
import json
import os
from typing import List, Dict


@dataclass
class Turn:
    ts: str
    speaker: str  # user | agent:name
    text: str


from typing import Callable, Optional


class Transcript:
    def __init__(self, on_add: Optional[Callable[[Turn], None]] = None):
        self.turns: List[Turn] = []
        self.on_add = on_add
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(os.getcwd(), "transcripts")
        os.makedirs(self.dir, exist_ok=True)
        self.base = os.path.join(self.dir, ts)
        self.jsonl_path = self.base + ".jsonl"
        self.txt_path = self.base + ".txt"

    def add(self, speaker: str, text: str):
        t = Turn(ts=datetime.now().isoformat(timespec="seconds"), speaker=speaker, text=text)
        self.turns.append(t)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write(f"[{t.ts}] {speaker}: {text}\n")
        if self.on_add:
            try:
                self.on_add(t)
            except Exception:
                pass

    def as_messages(self) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        for t in self.turns:
            if t.speaker.startswith("agent:"):
                msgs.append({"role": "agent", "content": f"{t.speaker.split(':',1)[1]}: {t.text}"})
            else:
                msgs.append({"role": "user", "content": t.text})
        return msgs
