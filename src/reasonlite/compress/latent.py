from __future__ import annotations
from typing import List, Tuple
from .api import CompressionReport
from .metrics import token_len, token_set, jaccard

class LatentBottleneckStub:
    """Encode steps into a compact latent and decode to a brief canonical step.
    This is a placeholder for a real encoder/decoder; useful for wiring & metrics.
    """
    def __init__(self, latent_size: int = 8):
        self.latent_size = latent_size

    def __call__(self, steps: List[str]) -> Tuple[List[str], CompressionReport]:
        if not steps:
            return [], CompressionReport(0,0,1.0,1.0,{"latent": []})
        # Fake 'encoding': take first N unique tokens
        toks = list(dict.fromkeys(" ".join(steps).lower().split()))
        latent = toks[: self.latent_size]
        # Fake 'decoding': join salient tokens
        decoded = [" ".join(latent) + "."]
        o_len = token_len(steps)
        c_len = token_len(decoded)
        ratio = (c_len / o_len) if o_len > 0 else 1.0
        fid = jaccard(token_set(decoded), token_set(steps))
        rep = CompressionReport(o_len, c_len, ratio, fid, {"latent": latent})
        return decoded, rep
