
from __future__ import annotations
from typing import Dict, Any, List, Optional
from ..distill.api import Student

class StudentBridgeModel:
    """Minimal adapter that exposes a text-generation-like interface backed by a ReasonLite `Student`.
    This can be used for tiny local sanity checks or custom tasks without external packages."""
    def __init__(self, student: Student):
        self.student = student

    def generate(self, prompts: List[str]) -> List[str]:
        # For QA-style tasks, 'answer' is the 'generation' here
        return self.student.predict_answer(prompts)

    def generate_trace(self, prompts: List[str]) -> List[List[str]]:
        return self.student.predict_trace(prompts)

def evaluate_qa(student: Student, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate a Student on a simple QA dataset: [{'input': str, 'target': str}]."""
    bridge = StudentBridgeModel(student)
    preds = bridge.generate([ex['input'] for ex in dataset])
    golds = [ex['target'] for ex in dataset]
    correct = 0
    for p, g in zip(preds, golds):
        if str(p).strip().lower() == str(g).strip().lower():
            correct += 1
    acc = correct / max(1, len(golds))
    return {"size": len(dataset), "acc": acc}
