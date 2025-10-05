from typing import Iterator, Dict
from ..core.datamodels import TraceSample
import random

OPS = [('+', lambda a,b: a+b), ('-', lambda a,b: a-b), ('*', lambda a,b: a*b)]

def gen_samples(n: int, seed: int = 42) -> Iterator[TraceSample]:
    random.seed(seed)
    for _ in range(n):
        a = random.randint(1, 99)
        b = random.randint(1, 99)
        op, fn = random.choice(OPS)
        input_text = f"What is {a} {op} {b}?"
        target = str(fn(a,b))
        yield TraceSample(input_text=input_text, target_answer=target, meta={"a": a, "b": b, "op": op})
