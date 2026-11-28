"""Quality rules DSL (declarative replacement of hardcoded rules).

The DSL file (``rules.dsl``) declares, instead of Python if/else rules:

  * trigger rules  - recommendation candidates added when the project source
                     matches a predicate (``contains_all`` / ``contains_any`` /
                     ``regex``);
  * mining         - how recommendation candidates are extracted from LLM
                     output lines;
  * fitness        - the genetic-improvement fitness of a candidate
                     (normalized length base + weighted predicate bonuses);
  * thresholds     - hotspot thresholds for the MetricsTree module.

Grammar (one statement per indented line, ``#`` comments)::

    rule <id>
        when contains_all <literal>...      # every literal present
        when contains_any <literal>...      # at least one present
        when regex <pattern>                # case-insensitive re.search
        then recommend <text>

    mine
        min_length <int>
        strip_chars <string>
        keep_if <predicate>

    fitness
        base length_cap <int>
        bonus <weight> when <predicate>

    thresholds
        <metric> warn <value> crit <value>
        <metric> warn_below <value> crit_below <value>
"""

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class DslError(ValueError):
    """Raised for malformed DSL input (message includes file:line)."""


@dataclass(frozen=True)
class WhenPredicate:
    kind: str  # contains_all | contains_any | regex
    args: Tuple[str, ...]

    def matches(self, text: str) -> bool:
        if self.kind == "contains_all":
            return all(argument in text for argument in self.args)
        if self.kind == "contains_any":
            return any(argument in text for argument in self.args)
        if self.kind == "regex":
            return re.search(self.args[0], text, re.IGNORECASE) is not None
        raise DslError(f"unknown predicate kind '{self.kind}'")

    def describe(self) -> str:
        return f"{self.kind} {' '.join(repr(a) for a in self.args)}"


@dataclass
class Rule:
    rule_id: str
    predicate: Optional[WhenPredicate] = None
    text: Optional[str] = None


@dataclass
class MineSpec:
    min_length: int = 0
    strip_chars: str = ""
    keep_if: Optional[WhenPredicate] = None


@dataclass
class FitnessSpec:
    base_cap: int = 140
    bonuses: List[Tuple[float, WhenPredicate]] = field(default_factory=list)

    def score(self, text: str) -> float:
        score = min(len(text), self.base_cap) / self.base_cap if self.base_cap else 0.0
        for weight, predicate in self.bonuses:
            if predicate.matches(text):
                score += weight
        return round(score, 4)


@dataclass
class QualityDsl:
    rules: List[Rule]
    mine: Optional[MineSpec]
    fitness_spec: FitnessSpec
    thresholds: Dict[str, Dict[str, float]]
    source: str = "<default>"

    # --------------------------------------------------------------- actions

    def recommendation_candidates(self, project_data: str,
                                  results: List[Dict[str, Any]]) -> List[str]:
        """Build recommendation candidates: mined LLM lines, then rule texts."""
        text = "\n".join(str(item.get("response") or "")
                         for item in results or [])
        candidates: List[str] = []
        if self.mine is not None:
            for line in text.splitlines():
                cleaned = line.strip(self.mine.strip_chars) \
                    if self.mine.strip_chars else line.strip(" -*")
                if len(cleaned) < self.mine.min_length:
                    continue
                if self.mine.keep_if is not None and \
                        not self.mine.keep_if.matches(line):
                    continue
                candidates.append(cleaned)
        for rule in self.rules:
            if rule.predicate is not None and \
                    rule.predicate.matches(project_data or ""):
                candidates.append(rule.text)
        return candidates

    def fitness(self, candidate: str) -> float:
        return self.fitness_spec.score(candidate)

    # ----------------------------------------------------------------- load

    @classmethod
    def load(cls, path: Optional[str] = None) -> "QualityDsl":
        """Load rules.dsl (explicit path, then next to this module) or the built-in default."""
        candidates = [Path(path)] if path else []
        candidates.append(Path(__file__).resolve().parent / "rules.dsl")
        for candidate in candidates:
            if candidate.exists():
                return cls.from_text(candidate.read_text(encoding="utf-8"),
                                     source=str(candidate))
        return cls.from_text(DEFAULT_DSL, source="<built-in default>")

    @classmethod
    def from_text(cls, text: str, source: str = "<text>") -> "QualityDsl":
        return parse(text, source=source)


# ---------------------------------------------------------------------- parse

def _parse_predicate(tokens: List[str], source: str, lineno: int) -> WhenPredicate:
    if not tokens:
        raise DslError(f"{source}:{lineno}: empty predicate")
    kind = tokens[0]
    if kind in ("contains_all", "contains_any"):
        args = [token for token in tokens[1:]
                if token not in ("when", "then")]
        if not args:
            raise DslError(f"{source}:{lineno}: '{kind}' requires literals")
        return WhenPredicate(kind, tuple(args))
    if kind == "regex":
        if len(tokens) != 2:
            raise DslError(f"{source}:{lineno}: 'regex' requires exactly one pattern")
        try:
            re.compile(tokens[1])
        except re.error as error:
            raise DslError(f"{source}:{lineno}: bad regex '{tokens[1]}': {error}")
        return WhenPredicate("regex", (tokens[1],))
    raise DslError(f"{source}:{lineno}: unknown predicate '{kind}'")


def parse(text: str, source: str = "<dsl>") -> QualityDsl:
    rules: List[Rule] = []
    mine: Optional[MineSpec] = None
    fitness: FitnessSpec = FitnessSpec()
    thresholds: Dict[str, Dict[str, float]] = {}

    block: Optional[str] = None
    current_rule: Optional[Rule] = None

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not raw[0].isspace():
            tokens = shlex.split(line)
            header = tokens[0]
            if header == "rule":
                if len(tokens) < 2:
                    raise DslError(f"{source}:{lineno}: 'rule' requires an id")
                current_rule = Rule(rule_id=tokens[1])
                rules.append(current_rule)
                block = "rule"
            elif header in ("mine", "fitness", "thresholds"):
                block = header
                current_rule = None
                if header == "mine":
                    mine = MineSpec()
                elif header == "fitness":
                    fitness = FitnessSpec()
            else:
                raise DslError(f"{source}:{lineno}: unknown block '{header}'")
            continue

        # indented statement inside the active block
        if block == "rule":
            if current_rule is None:
                raise DslError(f"{source}:{lineno}: statement outside of a 'rule' block")
            if line.startswith("when "):
                current_rule.predicate = _parse_predicate(
                    shlex.split(line[len("when "):].strip()), source, lineno)
            elif line.startswith("then "):
                rest = line[len("then "):].strip()
                if not rest.startswith("recommend"):
                    raise DslError(
                        f"{source}:{lineno}: unsupported action "
                        f"(expected 'then recommend <text>')")
                value = rest[len("recommend"):].strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                if not value:
                    raise DslError(f"{source}:{lineno}: 'recommend' requires text")
                current_rule.text = value
            else:
                raise DslError(
                    f"{source}:{lineno}: expected 'when ...' or "
                    f"'then recommend ...' inside rule '{current_rule.rule_id}'")
        elif block == "mine":
            tokens = shlex.split(line)
            if tokens[0] == "min_length":
                mine.min_length = int(tokens[1])
            elif tokens[0] == "strip_chars":
                # parse the raw line so the exact strip characters are preserved
                value = line[len("strip_chars"):].strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                mine.strip_chars = value
            elif tokens[0] == "keep_if":
                mine.keep_if = _parse_predicate(tokens[1:], source, lineno)
            else:
                raise DslError(f"{source}:{lineno}: unknown mine statement '{tokens[0]}'")
        elif block == "fitness":
            tokens = shlex.split(line)
            if tokens[0] == "base":
                if len(tokens) != 3 or tokens[1] != "length_cap":
                    raise DslError(
                        f"{source}:{lineno}: expected 'base length_cap <int>'")
                fitness.base_cap = int(tokens[2])
            elif tokens[0] == "bonus":
                if len(tokens) < 4 or tokens[2] != "when":
                    raise DslError(
                        f"{source}:{lineno}: expected 'bonus <weight> when <predicate>'")
                fitness.bonuses.append(
                    (float(tokens[1]), _parse_predicate(tokens[3:], source, lineno)))
            else:
                raise DslError(f"{source}:{lineno}: unknown fitness statement '{tokens[0]}'")
        elif block == "thresholds":
            tokens = shlex.split(line)
            if len(tokens) < 3:
                raise DslError(
                    f"{source}:{lineno}: expected '<metric> warn <v> crit <v>'")
            metric = tokens[0]
            values: Dict[str, float] = {}
            i = 1
            while i < len(tokens):
                key = tokens[i]
                if key in ("warn", "crit", "warn_below", "crit_below") \
                        and i + 1 < len(tokens):
                    values[key] = float(tokens[i + 1])
                    i += 2
                else:
                    raise DslError(
                        f"{source}:{lineno}: unknown threshold key '{key}'")
            thresholds[metric] = values
        else:
            raise DslError(f"{source}:{lineno}: statement outside of a block")

    for rule in rules:
        if rule.predicate is None or not rule.text:
            raise DslError(
                f"{source}: rule '{rule.rule_id}' needs both 'when' and 'then recommend'")
    return QualityDsl(rules=rules, mine=mine, fitness_spec=fitness,
                      thresholds=thresholds, source=source)


# ------------------------------------------------------------------- defaults

DEFAULT_DSL = """
# AgentAI quality rules (default DSL).
# Declares trigger rules, LLM-output mining, candidate fitness and
# MetricsTree hotspot thresholds instead of hardcoded Python rules.

rule exception_paths
    when contains_all "try:" "except"
    then recommend "Add tests for exception paths and verify error messages remain actionable."

rule async_paths
    when regex "async def|asyncio"
    then recommend "Test async cancellation, timeout, and failure propagation explicitly."

rule conditionals
    when contains_any "if "
    then recommend "Cover both branches of each conditional with boundary-value tests."

mine
    min_length 25
    strip_chars " -*"
    keep_if regex "test|fix|error|exception|bug|recommend"

fitness
    base length_cap 140
    bonus 0.35 when regex "test|tests"
    bonus 0.25 when regex "error|exception|boundary|async"

thresholds
    cyclomatic warn 10 crit 20
    npath warn 16 crit 64
    cognitive warn 15 crit 30
    mi warn_below 60 crit_below 30
"""
