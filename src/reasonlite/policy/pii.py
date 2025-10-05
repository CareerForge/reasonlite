
from __future__ import annotations
import re
from typing import Tuple

EMAIL = re.compile(r"""\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b""")
PHONE = re.compile(r"""(\+?\d{1,2}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}""")
IPV4 = re.compile(r"""\b(?:\d{1,3}\.){3}\d{1,3}\b""")
CREDIT = re.compile(r"""\b(?:\d[ -]*?){13,19}\b""")

def scrub_text(s: str) -> Tuple[str, bool]:
    if not s:
        return s, False
    had = False
    def repl(m):
        nonlocal had
        had = True
        return "[REDACTED]"
    s = EMAIL.sub(repl, s)
    s = PHONE.sub(repl, s)
    s = IPV4.sub(repl, s)
    s = CREDIT.sub(repl, s)
    return s, had
