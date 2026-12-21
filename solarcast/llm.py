"""OpenAI-compatible chat client with free / local presets (Ollama, Groq, Gemini, OpenRouter)."""
from __future__ import annotations

import os
from dataclasses import dataclass

import requests

PRESETS = {
    "ollama": ("http://localhost:11434/v1", "llama3.2"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.0-flash"),
    "openrouter": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct:free"),
}


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str = ""

    @classmethod
    def from_env(cls, env=None) -> "LLMConfig | None":
        env = os.environ if env is None else env
        base, model = PRESETS.get(env.get("LLM_PROVIDER", "").strip().lower(), ("", ""))
        base = (env.get("LLM_BASE_URL") or base).rstrip("/")
        model = env.get("LLM_MODEL") or model
        key = env.get("LLM_API_KEY", "")
        if not base or not model:
            return None
        if not key and not any(h in base for h in ("localhost", "127.0.0.1")):
            return None
        return cls(base, model, key)


def chat(cfg: LLMConfig, messages: list[dict], tools: list[dict], timeout: float = 45.0) -> dict:
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    r = requests.post(f"{cfg.base_url}/chat/completions", headers=headers, timeout=timeout,
                      json={"model": cfg.model, "messages": messages, "tools": tools, "temperature": 0.1})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]
