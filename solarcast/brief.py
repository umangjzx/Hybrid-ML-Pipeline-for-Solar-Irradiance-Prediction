"""Operator brief. Numbers come from the forecast; an optional LLM may reword but must keep every number."""
from __future__ import annotations

import json
import re
from typing import Callable

from .llm import LLMConfig, chat as http_chat

SYSTEM = ("Rewrite this solar forecast note for a plant operator in 2-3 sentences. Keep every number exactly. Do not add "
          'numbers or promises. Reply with JSON {"text": str}.')


def rule_text(fc: dict) -> str:
    hz = fc["horizons_min"]
    parts = [f"in {m} min: {v['median']:.2f} kW/m2 (80% range {v['p10']:.2f}-{v['p90']:.2f})" for m, v in sorted(hz.items())]
    first, last = hz[min(hz)]["median"], hz[max(hz)]["median"]
    trend = "rising" if last > first * 1.15 + 0.02 else "falling" if last < first * 0.85 - 0.02 else "roughly steady"
    return f"Irradiance outlook from {fc['origin']}: " + "; ".join(parts) + f". Trend: {trend}."


def _nums(s: str) -> set[str]:
    return set(re.findall(r"\d+\.\d+|\d+", s))


class Briefer:
    def __init__(self, llm: LLMConfig | None = None, chat_fn: Callable = http_chat):
        self.llm = llm if llm is not None else LLMConfig.from_env()
        self.chat_fn = chat_fn

    def write(self, fc: dict) -> dict:
        text, mode = rule_text(fc), "rules"
        if self.llm:
            try:
                msg = self.chat_fn(self.llm, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], None)
                raw = (msg.get("content") or "").strip()
                if raw.startswith("```"):
                    raw = raw.strip("`").removeprefix("json").strip()
                cand = str(json.loads(raw)["text"]).strip()[:700]
                if _nums(text) - {fc["origin"][:4]} <= _nums(cand) and not (_nums(cand) - _nums(text)):
                    text, mode = cand, f"llm:{self.llm.model}"
            except Exception:
                pass
        return {"text": text, "mode": mode}
