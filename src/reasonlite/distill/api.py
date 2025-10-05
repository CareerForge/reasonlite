
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Protocol, Iterable, Optional, Dict
from ..core.datamodels import TraceSample, Trace

class Teacher(Protocol):
    def annotate(self, samples: Iterable[TraceSample]) -> List[TraceSample]:
        ...

class Student(Protocol):
    def predict_answer(self, inputs: List[str]) -> List[str]:
        ...
    def predict_trace(self, inputs: List[str]) -> List[List[str]]:
        ...
    def predict_answer_n(self, inputs: List[str], k: int) -> List[List[str]]:
        return [self.predict_answer(inputs) for _ in range(k)]
    def predict_trace_n(self, inputs: List[str], k: int) -> List[List[List[str]]]:
        return [self.predict_trace(inputs) for _ in range(k)]

@dataclass
class LossConfig:
    mode: str = "mixed"                 # 'answer_only' | 'trace_kd' | 'mixed' | 'consistency'
    alpha_trace: float = 0.6            # weight of trace loss when mixed
    alpha_answer: float = 0.4           # weight of answer loss when mixed
    consistency_k: int = 3              # number of samples for self-/teacher-consistency
    trace_mask_stopwords: bool = True   # mask filler words in trace similarity
    length_penalty_lambda: float = 0.0  # penalize long student traces (0 = off)
    solver_aux_weight: float = 0.0      # penalty weight for mismatch with solver answer
    contrastive_weight: float = 0.0     # scale for contrastive trace objective
    contrastive_temp: float = 0.5       # temperature for InfoNCE
    num_negatives: int = 8              # negatives per example for contrastive loss
    # Probes
    probe_aux_weight: float = 0.0       # penalty added as weight * (1 - avg_probe_score)
    probe_list: List[str] = None        # which probes to run
    # Verifiers
    verifier_aux_weight: float = 0.0    # penalty added as weight * (1 - avg_verifier_score)
    verifier_list: List[str] = None     # which verifiers to run

@dataclass
class TrainConfig:
    epochs: int = 2
    batch_size: int = 16
    seed: int = 42
