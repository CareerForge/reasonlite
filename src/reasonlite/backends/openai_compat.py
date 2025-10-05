
from __future__ import annotations
from typing import List
from .base import TextGenRunner, BackendUnavailable

class OpenAICompatRunner(TextGenRunner):
    """Minimal placeholder: expects `openai` package and an env var OPENAI_API_KEY or base URL for compat servers.
    Users can subclass/extend to call /v1/chat/completions etc. Here we raise a clear message to avoid surprises.
    """
    def __init__(self, model_name: str, base_url: str | None = None):
        try:
            import openai  # type: ignore
        except Exception as e:
            raise BackendUnavailable(f"openai package not available: {e}")
        raise BackendUnavailable("OpenAI-compatible backend is a stub in this build. Implement client call in your environment.")
