
import re

def parse_arith(prompt: str):
    text = prompt.lower().replace("what is", "").replace("?", "").strip()
    m = re.search(r"(-?\d+)\s*([+\-*/x])\s*(-?\d+)", text)
    if not m:
        return None, None, None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op == 'x': op = '*'
    return a, op, b

def needs_carry(a:int, b:int)->bool:
    return (a % 10) + (b % 10) >= 10

def needs_borrow(a:int, b:int)->bool:
    return (a % 10) < (b % 10)

def normalize(s:str)->str:
    return " ".join((s or "").lower().split())
