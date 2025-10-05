
from __future__ import annotations
from typing import Iterable, List, Dict
from ..core.datamodels import TraceSample
from .api import LossConfig, TrainConfig, Student
from .losses import LossComputer
from ..core.utils import dump_jsonl
from ..probes.suite import ProbeRunner
from ..sym.verify_runner import VerifierRunner
from ..policy.cot_policy import get_policy
from ..policy.guards import redact_row_for_debug
import os, json

MAX_DEBUG_SAMPLES = 4  # per step

class Distiller:
    def __init__(self, runs_dir: str, student: Student, loss_cfg: LossConfig | None = None, train_cfg: TrainConfig | None = None):
        self.runs_dir = runs_dir
        os.makedirs(self.runs_dir, exist_ok=True)
        self.student = student
        self.loss_cfg = loss_cfg or LossConfig()
        self.train_cfg = train_cfg or TrainConfig()
        self.loss_fn = LossComputer(self.loss_cfg)
        self.probes = ProbeRunner(enabled=self.loss_cfg.probe_list or ["carry_borrow","op_alignment","redundancy"])
        self.verifiers = VerifierRunner(enabled=self.loss_cfg.verifier_list or ["equation","trace_math_consistency"], mode="online")

    def _batches(self, data: List[TraceSample], bs: int):
        for i in range(0, len(data), bs):
            yield data[i:i+bs]

    def train(self, dataset: Iterable[TraceSample]):
        data = list(dataset)
        logs: List[Dict] = []
        debug_rows: List[Dict] = []
        K = max(1, int(self.loss_cfg.consistency_k))
        pol = get_policy()
        for epoch in range(1, self.train_cfg.epochs + 1):
            for it, batch in enumerate(self._batches(data, self.train_cfg.batch_size)):
                inputs = [s.input_text for s in batch]
                answers = self.student.predict_answer(inputs)
                if pol.allow_emit_traces:
                    traces  = self.student.predict_trace(inputs)
                else:
                    traces = [[] for _ in inputs]
                student_preds = {"answers": answers, "traces": traces}
                if K > 1 and hasattr(self.student, "predict_answer_n"):
                    answers_k = self.student.predict_answer_n(inputs, K)
                    student_preds["answers_k"] = answers_k
                metrics = self.loss_fn.compute(batch, student_preds)

                probe_scores = self.probes.run_batch(batch, answers, traces)
                if self.loss_cfg.probe_aux_weight > 0.0 and probe_scores:
                    avg_probe = sum(probe_scores.values()) / len(probe_scores)
                    metrics["loss"] += self.loss_cfg.probe_aux_weight * (1.0 - avg_probe)
                for k, v in probe_scores.items():
                    metrics[f"probe_{k}"] = v

                verify_scores = self.verifiers.run_batch(batch, answers, traces)
                if self.loss_cfg.verifier_aux_weight > 0.0 and verify_scores:
                    avg_ver = sum(verify_scores.values()) / len(verify_scores)
                    metrics["loss"] += self.loss_cfg.verifier_aux_weight * (1.0 - avg_ver)
                for k, v in verify_scores.items():
                    metrics[f"verify_{k}"] = v

                metrics.update({"epoch": epoch, "iter": it})
                logs.append(metrics)

                # Debug sample snapshots (first few in batch), with redaction
                for j, s in enumerate(batch[:MAX_DEBUG_SAMPLES]):
                    row = {
                        "epoch": epoch,
                        "iter": it,
                        "input": s.input_text,
                        "target": s.target_answer,
                        "teacher_trace": s.teacher_trace,
                        "pred_answer": answers[j] if j < len(answers) else None,
                        "pred_trace": traces[j] if j < len(traces) else None,
                        "meta": s.meta,
                    }
                    debug_rows.append(redact_row_for_debug(row))

        dump_jsonl(os.path.join(self.runs_dir, "metrics.jsonl"), logs)
        # write debug samples
        with open(os.path.join(self.runs_dir, "examples_debug.jsonl"), "w", encoding="utf-8") as f:
            for r in debug_rows:
                f.write(json.dumps(r) + "\n")
        return {"final": logs[-1] if logs else {}}
