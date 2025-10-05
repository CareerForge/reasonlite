
from __future__ import annotations
from typing import Dict, List, Tuple, Iterable
from ..core.datamodels import TraceSample
from .api import LossConfig

STOPWORDS = set("""a an the and or of to in is are was were be been being by for with on at from as that this these those it its it's into over under up down out if then else while where when which who whom whose what how why do does did doing done have has had having not no yes true false therefore thus hence so anyway okay ok get result""".split())

def _normalize_text(s: str) -> str:
    return ' '.join((s or '').lower().strip().split())

def _tokenize(s: str, mask_sw: bool):
    toks = _normalize_text(s).split()
    if mask_sw:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks

def _step_set(trace_steps: List[str], mask_sw: bool) -> set:
    toks = []
    for st in trace_steps:
        toks += _tokenize(st, mask_sw)
    return set(toks)

def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / max(1, union)

def _avg_len_steps(steps: List[str], mask_sw: bool) -> int:
    return sum(len(_tokenize(s, mask_sw)) for s in steps)

def _maj(strings: List[str]) -> str:
    counts = {}
    for s in strings:
        k = _normalize_text(s)
        counts[k] = counts.get(k, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda x: x[1])[0]

class LossComputer:
    """Reasoning-aware loss with masking, length penalty, solver aux,
    self-consistency (answers), and contrastive rationale objective."""
    def __init__(self, cfg: LossConfig):
        self.cfg = cfg

    def _answer_loss(self, preds: List[str], batch: List[TraceSample]) -> Tuple[float, float]:
        corr = 0
        n = len(batch)
        for p, s in zip(preds, batch):
            corr += 1 if _normalize_text(p) == _normalize_text(s.target_answer or '') else 0
        acc = corr / max(1, n)
        return (1.0 - acc), acc

    def _trace_kd_loss(self, pred_traces: List[List[str]], batch: List[TraceSample]) -> Tuple[float, float]:
        sims = []
        penalties = []
        for st_steps, s in zip(pred_traces, batch):
            student_set = _step_set(st_steps, self.cfg.trace_mask_stopwords)
            teacher_steps = s.teacher_trace or []
            teacher_set = set()
            for t in teacher_steps:
                teacher_set |= _step_set([t], self.cfg.trace_mask_stopwords)
            sim = _jaccard(student_set, teacher_set)
            sims.append(sim)
            if self.cfg.length_penalty_lambda > 0.0:
                st_len = _avg_len_steps(st_steps, self.cfg.trace_mask_stopwords)
                te_len = max(1, sum(_avg_len_steps([t], self.cfg.trace_mask_stopwords) for t in teacher_steps) // max(1, len(teacher_steps)))
                penalty = self.cfg.length_penalty_lambda * max(0, (st_len - te_len)) / max(1, te_len)
            else:
                penalty = 0.0
            penalties.append(penalty)
        sim = sum(sims) / max(1, len(sims))
        pen = sum(penalties) / max(1, len(penalties))
        loss = (1.0 - sim) + pen
        return loss, sim

    def _consistency_answers(self, preds_k: List[List[str]], batch: List[TraceSample]) -> Tuple[float, float]:
        """Self-consistency over K student samples; penalize disagreement with the student's majority answer,
        and (optionally) teacher/target majority."""
        if not preds_k:
            return 0.0, 1.0
        # transpose: per example list of K predictions
        K = len(preds_k)
        M = len(preds_k[0])
        disagree = 0
        for j in range(M):
            ex_preds = [preds_k[i][j] for i in range(K)]
            maj = _maj(ex_preds)
            # treat 1 - fraction matching maj as inconsistency
            if len(ex_preds) == 0:
                continue
            mismatch = sum(1 for p in ex_preds if _normalize_text(p) != maj)
            disagree += mismatch / max(1, len(ex_preds))
        rate = disagree / max(1, M)
        return rate, 1.0 - rate

    def _contrastive_trace(self, pred_traces: List[List[str]], batch: List[TraceSample]) -> Tuple[float, float]:
        """InfoNCE-style contrast on trace tokens: positives are teacher token sets,
        negatives are other examples' teacher token sets within the batch."""
        if self.cfg.contrastive_weight <= 0.0:
            return 0.0, 0.0
        import math
        tau = max(1e-6, float(self.cfg.contrastive_temp))
        # build positive sets and negative pool
        pos_sets = []
        neg_pool = []
        for s in batch:
            teacher_steps = s.teacher_trace or []
            pos = set()
            for t in teacher_steps:
                pos |= _step_set([t], self.cfg.trace_mask_stopwords)
            pos_sets.append(pos)
        for s in batch:
            neg = set()
            te = s.teacher_trace or []
            for t in te:
                neg |= _step_set([t], self.cfg.trace_mask_stopwords)
            neg_pool.append(neg)
        # compute loss per example
        losses = []
        acc = 0
        N = len(batch)
        for i, st_steps in enumerate(pred_traces):
            z = _step_set(st_steps, self.cfg.trace_mask_stopwords)
            pos = pos_sets[i]
            # sample negatives from other examples (simple: all others, capped)
            negs = [neg_pool[j] for j in range(N) if j != i]
            negs = negs[: self.cfg.num_negatives] if self.cfg.num_negatives > 0 else negs
            # similarity by Jaccard
            def sim(a,b): return _jaccard(a,b)
            pos_sim = sim(z, pos)
            denom = math.exp(pos_sim / tau)
            for ng in negs:
                denom += math.exp(sim(z, ng) / tau)
            loss_i = - (pos_sim / tau) + math.log(max(denom, 1e-6))
            losses.append(loss_i)
            # accuracy proxy: pos_sim >= all neg sims
            ng_max = max([sim(z, ng) for ng in negs], default=0.0)
            acc += 1 if pos_sim >= ng_max else 0
        if not losses:
            return 0.0, 0.0
        return (sum(losses) / len(losses)) * self.cfg.contrastive_weight, acc / len(losses)

    def _solver_aux(self, preds: List[str], batch: List[TraceSample]) -> Tuple[float, float]:
        if self.cfg.solver_aux_weight <= 0.0:
            return 0.0, 0.0
        mismatches = 0
        count = 0
        for p, s in zip(preds, batch):
            solver_ans = s.meta.get("solver_answer")
            if solver_ans is not None:
                count += 1
                if _normalize_text(p) != _normalize_text(str(solver_ans)):
                    mismatches += 1
        if count == 0:
            return 0.0, 0.0
        rate = mismatches / count
        return self.cfg.solver_aux_weight * rate, 1.0 - rate

    def compute(self, batch: List[TraceSample], student_preds: Dict) -> Dict:
        mode = self.cfg.mode
        metrics: Dict[str, float] = {}
        # base components
        aloss, acc = self._answer_loss(student_preds["answers"], batch)
        tloss, tsim = self._trace_kd_loss(student_preds["traces"], batch)
        pen, s_agree = self._solver_aux(student_preds["answers"], batch)
        # optional self-consistency (uses student_preds_k if provided)
        cons_loss, cons_score = 0.0, 0.0
        if "answers_k" in student_preds and student_preds["answers_k"]:
            cons_loss, cons_score = self._consistency_answers(student_preds["answers_k"], batch)
        # optional contrastive rationale
        ctr_loss, ctr_acc = self._contrastive_trace(student_preds["traces"], batch)

        if mode == "answer_only":
            loss = aloss + pen + cons_loss + ctr_loss
            metrics.update({"loss": loss, "answer_acc": acc, "solver_agree": s_agree, "consistency_score": cons_score, "contrastive_acc": ctr_acc})
        elif mode == "trace_kd":
            loss = tloss + pen + cons_loss + ctr_loss
            metrics.update({"loss": loss, "trace_sim": tsim, "solver_agree": s_agree, "consistency_score": cons_score, "contrastive_acc": ctr_acc})
        elif mode == "consistency":
            # emphasize consistency; still include small components
            loss = cons_loss + 0.5 * aloss + pen + ctr_loss
            metrics.update({"loss": loss, "answer_acc": acc, "consistency_score": cons_score, "solver_agree": s_agree, "contrastive_acc": ctr_acc})
        elif mode == "mixed":
            base_loss = self.cfg.alpha_answer * aloss + self.cfg.alpha_trace * tloss
            loss = base_loss + pen + cons_loss + ctr_loss
            metrics.update({"loss": loss, "answer_acc": acc, "trace_sim": tsim, "solver_agree": s_agree, "consistency_score": cons_score, "contrastive_acc": ctr_acc})
        else:
            raise ValueError(f"Unknown loss mode: {mode}")
        return metrics
