from dataclasses import dataclass, field
from typing import List, Dict, Optional

@dataclass
class TraceSample:
    input_text: str
    target_answer: Optional[str] = None
    teacher_trace: Optional[List[str]] = None
    meta: Dict = field(default_factory=dict)

@dataclass
class Trace:
    steps: List[str]
    tokens: Optional[List[int]] = None
    cost: Optional[int] = None
    provenance: Dict = field(default_factory=dict)

@dataclass
class ProbeResult:
    name: str
    scores: Dict
    details: Dict = field(default_factory=dict)
