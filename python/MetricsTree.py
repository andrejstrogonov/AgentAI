"""Metrics tree: a functional copy of the IntelliJ IDEA code-metrics plugin.

Computes the same family of metrics the IDE exposes per code element and
aggregates them up a tree (function -> class -> file -> project):

  * cyclomatic complexity (McCabe)
  * NPath complexity (path count, Bishop)
  * cognitive complexity (Sonar-style approximation)
  * Halstead metrics (n1, n2, volume, difficulty, effort, bugs)
  * maintainability index (MI, the 171-based Halstead/cyclomatic/LOC formula
    used by IDE code-metrics):
        MI = max(0, min(100, (171 - 5.2*ln(V) - 0.23*CC - 16.2*ln(LOC)) * 100 / 171))
  * lines of code (physical / logical / comments / blank)

External functionality mirrored from the plugin:
  * a tree of code elements, each annotated with metric values,
  * rendering with children sortable by any metric (worst first),
  * hotspot detection against thresholds (supplied from the quality DSL),
  * JSON export.
"""

import ast
import io
import json
import keyword
import math
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

DEFAULT_IGNORE_DIRS = {
    "__pycache__", ".git", ".idea", ".venv", "venv", "node_modules",
    "experiments", "analysis_output", "tests",
}

# Built-in fallback thresholds (the quality DSL normally overrides these).
DEFAULT_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "cyclomatic": {"warn": 10, "crit": 20},
    "npath": {"warn": 16, "crit": 64},
    "cognitive": {"warn": 15, "crit": 30},
    "mi": {"warn_below": 60, "crit_below": 30},
}

_ADDITIVE = (
    "cyclomatic", "npath", "cognitive",
    "halstead_N1", "halstead_N2",
    "loc_physical", "loc_logical", "loc_comment", "loc_blank",
    "functions", "classes", "files",
)


def _halstead_from_counts(ops: Set[str], operands: Set[str],
                          n_ops: int, n_operands: int) -> Dict[str, float]:
    n1, n2 = len(ops), len(operands)
    N = n1 + n2
    volume = N * math.log2(N) if N > 1 else 0.0
    difficulty = (n1 / 2.0) * (n_operands / n2) if n2 and n_operands else 0.0
    return {
        "halstead_n1": n1,
        "halstead_n2": n2,
        "halstead_volume": round(volume, 4),
        "halstead_difficulty": round(difficulty, 4),
        "halstead_effort": round(difficulty * volume, 4),
        "halstead_bugs": round(volume / 30.0, 4),
    }


def _maintainability_index(volume: float, cyclomatic: float, loc: float) -> float:
    v = volume if volume > 1.0 else 1.0
    l = loc if loc > 1.0 else 1.0
    raw = 171.0 - 5.2 * math.log(v) - 0.23 * cyclomatic - 16.2 * math.log(l)
    return round(max(0.0, min(100.0, raw * 100.0 / 171.0)), 4)


def _halstead_counts(source: str) -> Tuple[Set[str], Set[str], int, int]:
    """Operator/operand vocabulary of a source fragment via the tokenizer."""
    ops: Set[str] = set()
    operands: Set[str] = set()
    n_ops = 0
    n_operands = 0
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type == tokenize.OP:
                if tok.string in ("(", ")", "[", "]", "{", "}", ",", ":"):
                    continue
                ops.add(tok.string)
                n_ops += 1
            elif tok.type == tokenize.NAME:
                word = tok.string
                if keyword.iskeyword(word):
                    ops.add(word)
                    n_ops += 1
                else:
                    operands.add(word)
                    n_operands += 1
            elif tok.type in (tokenize.NUMBER, tokenize.STRING):
                operands.add(tok.string)
                n_operands += 1
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        pass
    return ops, operands, n_ops, n_operands


def _cyclomatic(root) -> int:
    cc = 1
    for node in ast.walk(root):
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor,
                             ast.While, ast.ExceptHandler, ast.Assert)):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += max(0, len(node.values) - 1)
        elif isinstance(node, ast.comprehension):
            cc += 1 + len(node.ifs)
        elif isinstance(node, ast.Match):
            cc += max(0, len(node.cases) - 1)
    return cc


def _npath(root) -> int:
    value = 1
    for node in ast.walk(root):
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor,
                             ast.While, ast.ExceptHandler, ast.Assert)):
            value *= 2
        elif isinstance(node, ast.BoolOp):
            value *= 2 ** max(0, len(node.values) - 1)
        elif isinstance(node, ast.comprehension):
            value *= 2 ** (1 + len(node.ifs))
        elif isinstance(node, ast.Match):
            value *= max(2, len(node.cases))
    return value


def _cognitive(root) -> int:
    """Sonar-style cognitive complexity approximation for one function.

    +1 per if/elif/else, loop, except handler, assert; nesting increments
    for control flow nested inside other control flow; +1 per and/or
    boolean operator; +1 per comprehension for-clause. Nested functions and
    classes are not descended into (the metric is per-function, like the IDE).
    """
    score = 0

    def walk_stmts(stmts: Iterable, depth: int) -> None:
        for stmt in stmts:
            walk_stmt(stmt, depth)

    def walk_orelse(orelse: List, depth: int) -> None:
        nonlocal score
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            # elif chain: +1, no nesting increment
            score += 1
            walk_stmts(orelse[0].body, depth + 1)
            walk_orelse(orelse[0].orelse, depth)
        else:
            walk_stmts(orelse, depth + 1)

    def walk_stmt(stmt, depth: int) -> None:
        nonlocal score
        if isinstance(stmt, ast.If):
            score += 1 + depth
            walk_stmts(stmt.body, depth + 1)
            walk_orelse(stmt.orelse, depth)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            score += 1 + depth
            walk_stmts(stmt.body, depth + 1)
            walk_stmts(stmt.orelse, depth + 1)
        elif isinstance(stmt, ast.Try):
            walk_stmts(stmt.body, depth + 1)
            for handler in stmt.handlers:
                score += 1 + depth
                walk_stmts(handler.body, depth + 1)
            walk_stmts(stmt.orelse, depth + 1)
            walk_stmts(stmt.finalbody, depth + 1)
        elif isinstance(stmt, ast.Assert):
            score += 1 + depth
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef, ast.Lambda)):
            return  # do not descend into nested definitions

    walk_stmts(root.body, 0)

    # Boolean operators and comprehensions in the function's own subtree.
    stack = [root]
    while stack:
        node = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.BoolOp):
                score += max(0, len(child.values) - 1)
            elif isinstance(child, ast.comprehension):
                score += 1
            elif isinstance(child, ast.IfExp):
                score += 1
            stack.append(child)
    return score


_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _loop_degree(root) -> int:
    """Deepest loop nesting of a function body; a comprehension adds one level per generator.

    The iterable of a loop runs once per outer iteration, so it stays at the outer depth.
    """
    best = 0
    stack = [(stmt, 0) for stmt in root.body]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, _NESTED_SCOPES):
            continue
        best = max(best, depth)
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            inner = {id(child) for child in node.body + node.orelse}
            for child in ast.iter_child_nodes(node):
                stack.append((child, depth + 1 if id(child) in inner else depth))
        elif isinstance(node, _COMPREHENSIONS):
            stack.extend((child, depth + len(node.generators))
                         for child in ast.iter_child_nodes(node))
        else:
            stack.extend((child, depth) for child in ast.iter_child_nodes(node))
    return best


def _self_calls(root) -> int:
    """Call sites of the function's own name; name-based, so it also counts `obj.name(...)`."""
    count = 0
    for node in ast.walk(root):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == root.name:
                count += 1
            elif isinstance(func, ast.Attribute) and func.attr == root.name:
                count += 1
    return count


def _loc_stats(lines: List[str], start: int, end: int) -> Dict[str, int]:
    block = lines[start - 1:end]
    return {
        "loc_physical": len(block),
        "loc_blank": sum(1 for line in block if not line.strip()),
        "loc_comment": sum(1 for line in block if line.strip().startswith("#")),
    }


@dataclass
class MetricNode:
    name: str
    kind: str  # project | file | class | function
    path: str = ""
    line: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    children: List["MetricNode"] = field(default_factory=list)
    qualified: str = ""

    # internal Halstead vocabulary (kept out of `metrics`)
    ops: Set[str] = field(default_factory=set)
    operands: Set[str] = field(default_factory=set)
    n_ops: int = 0
    n_operands: int = 0

    def aggregate(self) -> "MetricNode":
        """Aggregate the subtree metrics up into this node (containers only)."""
        if not self.children:
            return self
        metrics: Dict[str, float] = {key: 0 for key in _ADDITIVE}
        ops: Set[str] = set()
        operands: Set[str] = set()
        n_ops = 0
        n_operands = 0
        for child in self.children:
            for key in _ADDITIVE:
                metrics[key] += child.metrics.get(key, 0)
            ops |= child.ops
            operands |= child.operands
            n_ops += child.n_ops
            n_operands += child.n_operands
        if self.kind == "class":
            metrics["classes"] = 1
        halstead = _halstead_from_counts(ops, operands, n_ops, n_operands)
        mi = _maintainability_index(
            halstead["halstead_volume"],
            metrics.get("cyclomatic", 0),
            metrics.get("loc_physical", 0),
        )
        self.ops = ops
        self.operands = operands
        self.n_ops = n_ops
        self.n_operands = n_operands
        self.metrics = {**metrics, **halstead, "mi": mi}
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "path": self.path,
            "line": self.line,
            "qualified": self.qualified,
            "metrics": {
                key: (round(value, 4) if isinstance(value, float) else value)
                for key, value in self.metrics.items()
            },
            "children": [child.to_dict() for child in self.children],
        }


class _FunctionBuilder:
    """Builds metric nodes for one parsed Python file."""

    def __init__(self, source: str, file_name: str, rel_path: str):
        self.source = source
        self.lines = source.splitlines()
        self.file_name = file_name
        self.rel_path = rel_path

    def _function_node(self, func, prefix: str, rel_path: str) -> MetricNode:
        start = func.lineno
        end = getattr(func, "end_lineno", start)
        source_slice = "\n".join(self.lines[start - 1:end])
        ops, operands, n_ops, n_operands = _halstead_counts(source_slice)
        loc = _loc_stats(self.lines, start, end)
        logical = sum(1 for node in ast.walk(func)
                      if isinstance(node, ast.stmt))
        name = func.name
        qualified = f"{rel_path}::{prefix}{name}" if prefix else f"{rel_path}::{name}"
        metrics = {
            "cyclomatic": _cyclomatic(func),
            "npath": _npath(func),
            "cognitive": _cognitive(func),
            "loop_degree": _loop_degree(func),
            "self_calls": _self_calls(func),
            "halstead_N1": n_ops,
            "halstead_N2": n_operands,
            "loc_physical": loc["loc_physical"],
            "loc_logical": logical,
            "loc_comment": loc["loc_comment"],
            "loc_blank": loc["loc_blank"],
            "functions": 1,
            "classes": 0,
            "files": 0,
        }
        metrics.update(_halstead_from_counts(ops, operands, n_ops, n_operands))
        metrics["mi"] = _maintainability_index(
            metrics["halstead_volume"], metrics["cyclomatic"], loc["loc_physical"])
        return MetricNode(
            name=name, kind="function", path=rel_path, line=start,
            metrics=metrics, qualified=qualified,
            ops=ops, operands=operands, n_ops=n_ops, n_operands=n_operands,
        )

    def _class_node(self, cls) -> MetricNode:
        node = MetricNode(name=cls.name, kind="class", path=self.rel_path,
                          line=cls.lineno,
                          qualified=f"{self.rel_path}::{cls.name}")
        for item in cls.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                node.children.append(self._function_node(item, f"{cls.name}.", self.rel_path))
        return node.aggregate()

    def build_file(self) -> MetricNode:
        node = MetricNode(name=self.file_name, kind="file", path=self.rel_path,
                          line=1, qualified=self.rel_path)
        for item in ast.parse(self.source).body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                node.children.append(self._function_node(item, "", self.rel_path))
            elif isinstance(item, ast.ClassDef):
                node.children.append(self._class_node(item))
        return node.aggregate()


class MetricsTree:
    """A tree of code elements with IDE-style code metrics at every node."""

    def __init__(self, root: MetricNode,
                 thresholds: Optional[Dict[str, Dict[str, float]]] = None):
        self.root = root
        self.thresholds = thresholds or dict(DEFAULT_THRESHOLDS)

    # ------------------------------------------------------------------ build

    @classmethod
    def build(cls, root: Union[str, Path],
              ignore_dirs: Optional[Set[str]] = None,
              thresholds: Optional[Dict[str, Dict[str, float]]] = None,
              ) -> "MetricsTree":
        """Build the metrics tree for a Python file or directory."""
        root_path = Path(root).expanduser().resolve()
        ignore = set(DEFAULT_IGNORE_DIRS if ignore_dirs is None else ignore_dirs)

        if root_path.is_file():
            files = [root_path]
            base = root_path.parent
        else:
            files = []
            for path in sorted(root_path.rglob("*.py")):
                rel = path.relative_to(root_path)
                if any(part in ignore for part in rel.parts[:-1]):
                    continue
                files.append(path)
            base = root_path

        project = MetricNode(
            name=root_path.name or "project", kind="project",
            path=str(root_path), line=1, qualified=root_path.name or "project",
        )
        for path in files:
            rel = str(path.relative_to(base)) if base != path.parent else path.name
            rel = rel.replace("\\", "/")
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
                file_node = _FunctionBuilder(source, path.name, rel).build_file()
            except (SyntaxError, ValueError) as error:
                file_node = MetricNode(
                    name=path.name, kind="file", path=rel, line=1,
                    qualified=rel, metrics={"parse_error": str(error)[:200]},
                )
            project.children.append(file_node)
        project.aggregate()
        return cls(project, thresholds)

    # ------------------------------------------------------------------ view

    def render_text(self, sort_by: Optional[str] = "cyclomatic") -> str:
        """Render the tree; children sorted by `sort_by` (worst first)."""
        title = f"METRICS TREE - {self.root.qualified}"
        header = (f"sorted by: {sort_by or '(source order)'}  |  "
                  f"columns: CC | NPath | Cog | MI | Vol | LOC")
        return "\n".join([title, header, self._format_node(self.root, sort_by)])

    @staticmethod
    def _row(node: MetricNode) -> str:
        m = node.metrics

        def col(key: str, width: int, decimals: int = 0) -> str:
            value = m.get(key, 0)
            if key == "npath" and value >= 100000:
                text = f"{value:.1e}"
            elif decimals:
                text = f"{value:.{decimals}f}"
            else:
                text = str(int(value))
            return f"{text:>{width}}"

        return (f"{col('cyclomatic', 4)} {col('npath', 9)} {col('cognitive', 4)} "
                f"{col('mi', 5, 1)} {col('halstead_volume', 8, 1)} "
                f"{col('loc_physical', 5)}")

    def _format_node(self, node: MetricNode, sort_by: Optional[str]) -> str:
        name = f"[{node.name}]" if node.kind == "project" else node.name
        extra = f"  (line {node.line})" if node.kind == "function" else ""
        parts = [f"{name:<32.32} {self._row(node)}{extra}"]
        if sort_by:
            children = sorted(node.children,
                              key=lambda c: -c.metrics.get(sort_by, 0))
        else:
            children = node.children
        for i, child in enumerate(children):
            connector = "└─ " if i == len(children) - 1 else "├─ "
            parts.append(f"{connector}{self._format_node(child, sort_by)}")
        return "\n".join(parts)

    # --------------------------------------------------------------- hotspots

    def _iter_functions(self, node: Optional[MetricNode] = None):
        node = node or self.root
        if node.kind == "function":
            yield node
            return
        for child in node.children:
            yield from self._iter_functions(child)

    def hotspots(self, top: int = 50) -> List[Dict[str, Any]]:
        """Functions whose metrics cross the (DSL) thresholds."""
        found: List[Dict[str, Any]] = []
        for func in self._iter_functions():
            for metric, spec in self.thresholds.items():
                value = func.metrics.get(metric)
                if value is None:
                    continue
                severity = None
                if "crit" in spec and value >= spec["crit"]:
                    severity = "crit"
                elif "warn" in spec and value >= spec["warn"]:
                    severity = "warn"
                elif "crit_below" in spec and value <= spec["crit_below"]:
                    severity = "crit"
                elif "warn_below" in spec and value <= spec["warn_below"]:
                    severity = "warn"
                if severity:
                    key = severity if severity in spec else f"{severity}_below"
                    found.append({
                        "qualified": func.qualified,
                        "path": func.path,
                        "name": func.name,
                        "line": func.line,
                        "metric": metric,
                        "value": value,
                        "threshold": spec.get(key),
                        "severity": severity,
                    })
        order = {"crit": 0, "warn": 1}
        found.sort(key=lambda h: (order[h["severity"]], -abs(h["value"])))
        return found[:top]

    # ----------------------------------------------------------------- export

    def summary(self) -> Dict[str, Any]:
        m = self.root.metrics
        return {
            "project": self.root.qualified,
            "files": int(m.get("files", 0)) or len(self.root.children),
            "classes": int(m.get("classes", 0)),
            "functions": int(m.get("functions", 0)),
            "loc_physical": int(m.get("loc_physical", 0)),
            "cyclomatic": int(m.get("cyclomatic", 0)),
            "halstead_volume": m.get("halstead_volume", 0),
            "mi": m.get("mi", 0),
            "hotspots": len(self.hotspots(top=10**6)),
            "thresholds": self.thresholds,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary(),
            "tree": self.root.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str)

    def save_json(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out
