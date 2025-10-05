from ..core.datamodels import TraceSample, ProbeResult

def arithmetic_probe(sample: TraceSample) -> ProbeResult:
    # toy: check if target is a digit string
    ok = sample.target_answer.isdigit() if sample.target_answer else False
    return ProbeResult(name="arithmetic_digit", scores={"is_digit": 1.0 if ok else 0.0}, details={})
