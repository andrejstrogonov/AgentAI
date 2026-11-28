"""Token-consumption metering for LLM scenarios.

Every LLM call in the pipeline is recorded with its prompt/completion token
counts (from the OpenAI-compatible `usage` field), the model, the pipeline
step, the wall-clock duration and the active scenario (sequential, parallel,
code_review, wake_sleep, ...). The meter aggregates consumption per scenario
and per model so each analysis scenario can be billed/reported separately.
"""

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


def usage_number(usage: Any, name: str) -> int:
    """Read one token-counter field from a `usage` object or dict (defensively)."""
    if usage is None:
        return 0
    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


@dataclass
class LlmCall:
    scenario: str
    step: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration_seconds: float = 0.0
    status: str = "ok"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TokenMeter:
    """Aggregates LLM token consumption per scenario, model and step.

    Scenarios are declared with the `scenario(...)` context manager; every
    `record(...)` call made while it is active is attributed to that scenario
    (nested contexts are supported: the innermost one wins).
    """

    def __init__(self, default_scenario: str = "unspecified"):
        self.default_scenario = default_scenario
        self.calls: List[LlmCall] = []
        self._stack: List[str] = []

    # ------------------------------------------------------------ scenarios

    @property
    def active_scenario(self) -> str:
        return self._stack[-1] if self._stack else self.default_scenario

    @contextmanager
    def scenario(self, name: str):
        self._stack.append(name)
        try:
            yield name
        finally:
            self._stack.pop()

    # ------------------------------------------------------------- recording

    def record(self, step: str, model: str, usage: Any = None,
               duration: Optional[float] = None, status: str = "ok",
               prompt_tokens: Optional[int] = None,
               completion_tokens: Optional[int] = None,
               total_tokens: Optional[int] = None) -> LlmCall:
        prompt = prompt_tokens if prompt_tokens is not None \
            else usage_number(usage, "prompt_tokens")
        completion = completion_tokens if completion_tokens is not None \
            else usage_number(usage, "completion_tokens")
        total = total_tokens if total_tokens is not None \
            else usage_number(usage, "total_tokens")
        if not total:
            total = prompt + completion
        call = LlmCall(
            scenario=self.active_scenario,
            step=step,
            model=model,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            duration_seconds=round(float(duration or 0.0), 4),
            status=status,
        )
        self.calls.append(call)
        return call

    # ------------------------------------------------------------ aggregation

    @staticmethod
    def _aggregate(calls: List[LlmCall]) -> Dict[str, Any]:
        by_model: Dict[str, Dict[str, int]] = {}
        prompt = completion = total = 0
        duration = 0.0
        for call in calls:
            prompt += call.prompt_tokens
            completion += call.completion_tokens
            total += call.total_tokens
            duration += call.duration_seconds
            model = by_model.setdefault(call.model, {
                "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "total_tokens": 0,
            })
            model["calls"] += 1
            model["prompt_tokens"] += call.prompt_tokens
            model["completion_tokens"] += call.completion_tokens
            model["total_tokens"] += call.total_tokens
        return {
            "calls": len(calls),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "duration_seconds": round(duration, 3),
            "by_model": by_model,
        }

    def by_scenario(self) -> Dict[str, Dict[str, Any]]:
        grouped: Dict[str, List[LlmCall]] = {}
        for call in self.calls:
            grouped.setdefault(call.scenario, []).append(call)
        return {name: self._aggregate(calls) for name, calls in grouped.items()}

    def report(self) -> Dict[str, Any]:
        """Full per-scenario token-consumption report (JSON-serializable)."""
        return {
            "scenarios": self.by_scenario(),
            "calls": [call.to_dict() for call in self.calls],
            "total_tokens": sum(call.total_tokens for call in self.calls),
        }

    # --------------------------------------------------------------- display

    def to_text(self) -> str:
        lines = ["Token usage by scenario:"]
        scenarios = self.by_scenario()
        if not scenarios:
            lines.append("  (no LLM calls recorded)")
            return "\n".join(lines)
        header = (f"{'scenario':<16} {'calls':>5} {'prompt':>9} "
                  f"{'completion':>11} {'total':>9} {'time(s)':>8}  models")
        lines.append(header)
        lines.append("-" * len(header))
        for name, agg in scenarios.items():
            lines.append(
                f"{name:<16} {agg['calls']:>5} {agg['prompt_tokens']:>9} "
                f"{agg['completion_tokens']:>11} {agg['total_tokens']:>9} "
                f"{agg['duration_seconds']:>8.2f}  {', '.join(sorted(agg['by_model']))}"
            )
        total = sum(agg["total_tokens"] for agg in scenarios.values())
        calls = sum(agg["calls"] for agg in scenarios.values())
        lines.append(f"{'TOTAL':<16} {calls:>5} {'':>9} {'':>11} {total:>9}")
        return "\n".join(lines)

    # ---------------------------------------------------------------- export

    def save_json(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.report(), indent=2, ensure_ascii=False),
                       encoding="utf-8")
        return out

    def reset(self) -> None:
        self.calls.clear()

    def now(self) -> float:
        return time.perf_counter()
