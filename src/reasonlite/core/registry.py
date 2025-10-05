from typing import Dict, Callable

class Registry:
    def __init__(self):
        self._items: Dict[str, Callable] = {}

    def register(self, name: str, obj: Callable):
        if name in self._items:
            raise ValueError(f"Already registered: {name}")
        self._items[name] = obj

    def get(self, name: str):
        if name not in self._items:
            raise KeyError(f"Not registered: {name}")
        return self._items[name]

    def list(self):
        return sorted(self._items.keys())
