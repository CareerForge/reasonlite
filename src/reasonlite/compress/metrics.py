from __future__ import annotations
from typing import List, Set

STOPWORDS = set("""a an the and or of to in is are was were be been being by for with on at from as that this these those it its it's into over under up down out if then else while where when which who whom whose what how why do does did doing done have has had having not no yes true false therefore thus hence so anyway okay ok get result""".split())

def _normalize(s: str) -> str:
    return ' '.join((s or '').lower().strip().split())

def token_len(steps: List[str], mask_sw: bool = True) -> int:
    toks = []
    for st in steps:
        ts = _normalize(st).split()
        if mask_sw:
            ts = [t for t in ts if t not in STOPWORDS]
        toks += ts
    return len(toks)

def token_set(steps: List[str], mask_sw: bool = True) -> Set[str]:
    toks = []
    for st in steps:
        ts = _normalize(st).split()
        if mask_sw:
            ts = [t for t in ts if t not in STOPWORDS]
        toks += ts
    return set(toks)

def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / max(1, union)
