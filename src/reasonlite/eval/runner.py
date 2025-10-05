from typing import Iterable, Dict
from ..core.datamodels import TraceSample
from ..probes.arithmetic import arithmetic_probe
from ..sym.checks import equation_verifier

def simple_eval(dataset: Iterable[TraceSample]) -> Dict:
    data = list(dataset)
    n = len(data)
    if n == 0:
        return {"acc": 0.0}
    # toy: 100% because we pretend student predicts gold
    acc = 1.0
    # run probes/verifiers
    p_ok = sum(arithmetic_probe(s).scores["is_digit"] for s in data) / n
    v_ok = sum(equation_verifier(s).scores["verified"] for s in data) / n
    return {"acc": acc, "probe_digit": p_ok, "verify": v_ok}
