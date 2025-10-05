from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Protocol

@dataclass
class CompressionReport:
    original_len: int
    compressed_len: int
    compression_ratio: float
    step_fidelity: float
    details: Dict

class Compressor(Protocol):
    def __call__(self, steps: List[str]) -> (List[str], CompressionReport):
        ...
