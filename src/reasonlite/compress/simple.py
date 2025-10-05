from ..core.datamodels import Trace

class PruneThenSummarize:
    def __init__(self, target_ratio: float = 0.5):
        self.target_ratio = target_ratio

    def __call__(self, trace: Trace) -> Trace:
        steps = trace.steps[:1]  # toy: keep first step only
        return Trace(steps=steps, tokens=None, cost=len(' '.join(steps)), provenance={"compressor": "prune_then_summarize"})
