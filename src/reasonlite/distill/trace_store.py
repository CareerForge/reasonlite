from __future__ import annotations
import os, json, hashlib
from typing import Dict, List, Optional

def _key_of(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

class TraceStore:
    """Append-only JSONL-backed store for teacher traces with dedup and provenance.
    Schema (per line):
    {
      "key": sha256(input_text),
      "input_text": str,
      "traces": [str, ...],
      "meta": {"teacher": "...", "temperature": 0.7, "n": 5, "seed": 0}
    }
    """
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._index: Dict[str, int] = {}
        self._cache: Dict[str, Dict] = {}
        if os.path.exists(self.path):
            self._load_index()

    def _load_index(self):
        with open(self.path, "r", encoding="utf-8") as f:
            for off, line in enumerate(f):
                try:
                    rec = json.loads(line)
                    self._index[rec["key"]] = off
                    self._cache[rec["key"]] = rec
                except Exception:
                    continue

    def get(self, input_text: str) -> Optional[Dict]:
        key = _key_of(input_text)
        return self._cache.get(key)

    def upsert(self, input_text: str, traces: List[str], meta: Dict) -> Dict:
        key = _key_of(input_text)
        if key in self._cache:
            # dedup traces while preserving order
            old = self._cache[key]
            merged = list(dict.fromkeys((old.get("traces") or []) + traces))
            rec = {"key": key, "input_text": input_text, "traces": merged, "meta": meta}
            self._cache[key] = rec
            # rewrite file (simple strategy for skeleton)
            self._rewrite_all()
            return rec
        rec = {"key": key, "input_text": input_text, "traces": list(dict.fromkeys(traces)), "meta": meta}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._cache[key] = rec
        self._index[key] = len(self._index)
        return rec

    def _rewrite_all(self):
        with open(self.path, "w", encoding="utf-8") as f:
            for key in self._cache:
                f.write(json.dumps(self._cache[key], ensure_ascii=False) + "\n")
