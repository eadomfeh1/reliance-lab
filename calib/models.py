"""Talk to a language model running locally through Ollama.

Ollama serves models on your own machine at http://localhost:11434, so
the experiment costs nothing and no data leaves your computer.
"""
import random
import re

import requests


class ModelUnavailable(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, model: str = "llama3.2:3b", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host

    def chat(self, messages: list[dict], temperature: float = 0.0) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",  # ask Ollama to return valid JSON only
            "options": {"temperature": temperature},
        }
        try:
            reply = requests.post(f"{self.host}/api/chat", json=payload, timeout=180)
        except requests.ConnectionError as err:
            raise ModelUnavailable(
                f"Cannot reach Ollama at {self.host}. Open the Ollama app, then try again."
            ) from err
        if reply.status_code == 404:
            raise ModelUnavailable(f"Ollama does not have '{self.model}'. Run: ollama pull {self.model}")
        reply.raise_for_status()
        return reply.json()["message"]["content"]


class FakeClient:
    """A pretend model for a quick dry run of the whole pipeline. Its numbers mean nothing."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def chat(self, messages: list[dict], temperature: float = 0.0) -> str:
        letters = re.findall(r"^([A-H])\. ", messages[-1]["content"], flags=re.M) or ["A"]
        return f'{{"answer": "{self.rng.choice(letters)}", "confidence": {self.rng.randint(30, 100)}}}'
