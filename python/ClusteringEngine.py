"""Multi-criteria fuzzy clustering of code units (FCM, LLM-free).

Cold-loop component of the wake-sleep architecture: every method of the
project is described by a vector of metrics computed locally from the AST
(method complexity, maintainability, coupling) and from the mutation engine
results (number and density of compile-verified mutants inside the method).
A deterministic fuzzy c-means (FCM) then assigns every unit to ALL clusters
with a membership degree mu in [0, 1]: a soft, multi-cluster assignment in
which a unit belongs to several clusters at once and the memberships of one
unit sum to one. Zero LLM tokens are spent.
"""

import ast
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IGNORED_DIRS = frozenset({
    "__pycache__", ".git", "node_modules", ".venv", "venv", "env", ".env",
    ".pytest_cache", "dist", "build", ".tox", ".idea", ".vscode",
})

# Units excluded from clustering: the test suite is the oracle of the
# mutation experiment and experiments.py is the experiment runner itself.
EXCLUDED_UNIT_FILES = frozenset({"experiments.py"})
EXCLUDED_UNIT_DIRS = frozenset({"tests"})

# Metric vector of a unit, in this order.
METRIC_NAMES = (
    "loc",          # physical lines of the method
    "complexity",   # cyclomatic number (branching points)
    "nesting",      # max control-flow nesting depth (if/for/while/try)
    "exceptions",   # number of except handlers
    "calls",        # number of call expressions
    "params",       # number of arguments
    "async",        # 1 for async methods, 0 otherwise
    "imports",      # distinct imported modules of the owning file
    "mutants",      # compile-verified mutants located inside the method
    "mut_density",  # mutants per line
)


def _cyclomatic(tree: ast.AST) -> int:
    cc = 1
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.IfExp)):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += max(0, len(node.values) - 1)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            cc += sum(len(gen.ifs) for gen in node.generators)
    return cc


def _max_nesting(stmts: List[ast.stmt], depth: int = 0, best: int = 0) -> int:
    """Max depth of nested if/for/while/try statements."""
    for node in stmts:
        if isinstance(node, (ast.If, ast.For, ast.While)):
            d = depth + 1
            best = max(best, d)
            best = _max_nesting(node.body, d, best)
            best = _max_nesting(node.orelse, d, best)
        elif isinstance(node, ast.Try):
            d = depth + 1
            best = max(best, d)
            best = _max_nesting(node.body, d, best)
            for handler in node.handlers:
                best = _max_nesting(handler.body, d, best)
            best = _max_nesting(node.orelse, d, best)
            best = _max_nesting(node.finalbody, depth, best)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue  # nested defs/classes are separate units
    return best


def _distinct_imports(tree: ast.AST) -> int:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return len(names)


def _collect_units(
    stmts: List[ast.stmt],
    file_rel: str,
    module_stem: str,
    n_imports: int,
    class_name: Optional[str],
    units: List[Dict[str, Any]],
) -> None:
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            units.append(_unit_metrics(node, file_rel, module_stem, n_imports, class_name))
            _collect_units(node.body, file_rel, module_stem, n_imports, class_name, units)
        elif isinstance(node, ast.ClassDef):
            _collect_units(node.body, file_rel, module_stem, n_imports, node.name, units)
        elif isinstance(node, ast.If):
            _collect_units(node.body, file_rel, module_stem, n_imports, class_name, units)
            _collect_units(node.orelse, file_rel, module_stem, n_imports, class_name, units)
        elif isinstance(node, (ast.For, ast.While)):
            _collect_units(node.body, file_rel, module_stem, n_imports, class_name, units)
            _collect_units(node.orelse, file_rel, module_stem, n_imports, class_name, units)
        elif isinstance(node, ast.Try):
            _collect_units(node.body, file_rel, module_stem, n_imports, class_name, units)
            for handler in node.handlers:
                _collect_units(handler.body, file_rel, module_stem, n_imports, class_name, units)
            _collect_units(node.orelse, file_rel, module_stem, n_imports, class_name, units)
            _collect_units(node.finalbody, file_rel, module_stem, n_imports, class_name, units)


def _unit_metrics(
    node: ast.FunctionDef,
    file_rel: str,
    module_stem: str,
    n_imports: int,
    class_name: Optional[str],
) -> Dict[str, Any]:
    start = node.lineno
    end = getattr(node, "end_lineno", start) or start
    loc = max(1, end - start + 1)
    params = (
        len(node.args.args) + len(node.args.posonlyargs) + len(node.args.kwonlyargs)
        + (1 if node.args.vararg else 0) + (1 if node.args.kwarg else 0)
    )
    label = f"{class_name}.{node.name}" if class_name else node.name
    return {
        "name": label,
        "file": file_rel,
        "line": start,
        "loc": loc,
        "complexity": _cyclomatic(node),
        "nesting": _max_nesting(node.body),
        "exceptions": sum(1 for n in ast.walk(node) if isinstance(n, ast.ExceptHandler)),
        "calls": sum(1 for n in ast.walk(node) if isinstance(n, ast.Call)),
        "params": params,
        "async": 1 if isinstance(node, ast.AsyncFunctionDef) else 0,
        "imports": n_imports,
        "mutants": 0,
        "mut_density": 0.0,
    }


def function_profiles(
    project_dir: str,
    mutants: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build the per-method metric table for the production units of a project.

    Mutants (records with ``file``/``line``/``compiled`` from
    ``MutationEngine``) are attributed to a unit when the mutant line falls
    inside the unit's line range in the same file.
    """
    project = Path(project_dir)
    mutants = mutants or []
    mut_lines: Dict[str, List[int]] = {}
    for m in mutants:
        if m.get("compiled") and m.get("line") is not None:
            mut_lines.setdefault(str(m["file"]), []).append(int(m["line"]))

    units: List[Dict[str, Any]] = []
    for path in sorted(project.rglob("*.py")):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.name in EXCLUDED_UNIT_FILES or any(p in EXCLUDED_UNIT_DIRS for p in path.parts):
            continue
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (SyntaxError, OSError):
            continue
        file_rel = str(path.relative_to(project))
        n_imports = _distinct_imports(tree)
        _collect_units(tree.body, file_rel, path.stem, n_imports, None, units)

    for unit in units:
        lines = mut_lines.get(unit["file"], [])
        n_mut = sum(1 for ln in lines if unit["line"] <= ln <= unit["line"] + unit["loc"] - 1)
        unit["mutants"] = n_mut
        unit["mut_density"] = round(n_mut / unit["loc"], 6)
    return units


def minmax_normalize(matrix: List[List[float]]) -> List[List[float]]:
    """Per-metric min-max normalization; a constant metric maps to 0.5."""
    n = len(matrix)
    if not n:
        return []
    d = len(matrix[0])
    out: List[List[float]] = [[0.0] * d for _ in range(n)]
    for j in range(d):
        col = [row[j] for row in matrix]
        lo, hi = min(col), max(col)
        if hi - lo < 1e-12:
            for i in range(n):
                out[i][j] = 0.5
        else:
            for i in range(n):
                out[i][j] = (matrix[i][j] - lo) / (hi - lo)
    return out


def fcm(
    points: List[List[float]],
    c: int = 3,
    m: float = 1.5,
    iters: int = 100,
    eps: float = 1e-6,
    seed: int = 7,
) -> Tuple[List[List[float]], List[List[float]], int]:
    """Deterministic fuzzy c-means (Bezdek).

    Returns ``(mu, centers, iters_used)`` where ``mu[i][k]`` is the
    membership degree of point ``i`` in cluster ``k``. For ``m > 1`` and
    distinct points every membership lies in (0, 1), i.e. every point
    belongs to all ``c`` clusters with different degrees.
    """
    n = len(points)
    d = len(points[0]) if n else 0
    if n == 0 or d == 0:
        return [], [], 0
    c = min(c, n)
    if not (m > 1.0):
        raise ValueError("fuzziness m must be > 1")
    rng = random.Random(seed)
    centers = [list(points[i]) for i in rng.sample(range(n), c)]
    mu: List[List[float]] = [[1.0 / c] * c for _ in range(n)]
    exponent = 2.0 / (m - 1.0)
    iters_used = 0
    for _ in range(iters):
        iters_used += 1
        new_mu: List[List[float]] = []
        for x in points:
            dists = [sum((x[j] - v[j]) ** 2 for j in range(d)) for v in centers]
            if min(dists) < 1e-12:
                new_mu.append([1.0 if dists[k] < 1e-12 else 0.0 for k in range(c)])
                continue
            row = []
            for k in range(c):
                s = 0.0
                for j in range(c):
                    s += (dists[k] / dists[j]) ** exponent
                row.append(1.0 / s)
            new_mu.append(row)
        mu = new_mu
        new_centers: List[List[float]] = []
        for k in range(c):
            wsum = sum(mu[i][k] ** m for i in range(n))
            if wsum < 1e-12:
                new_centers.append(list(centers[k]))
                continue
            new_centers.append(
                [sum(mu[i][k] ** m * points[i][j] for i in range(n)) / wsum for j in range(d)]
            )
        shift = max(
            sum((a[j] - b[j]) ** 2 for j in range(d)) ** 0.5
            for a, b in zip(centers, new_centers)
        )
        centers = new_centers
        if shift < eps:
            break
    return mu, centers, iters_used


class ClusteringEngine:
    """Runs algorithm 2: metrics -> min-max normalization -> FCM."""

    def __init__(
        self,
        c: int = 3,
        m: float = 2.0,
        seed: int = 7,
        iters: int = 100,
        eps: float = 1e-6,
    ):
        if c < 2:
            raise ValueError("c must be >= 2")
        self.c = c
        self.m = m
        self.seed = seed
        self.iters = iters
        self.eps = eps

    def run(
        self,
        project_dir: str,
        mutants: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        units = function_profiles(project_dir, mutants)
        raw = [[float(u[k]) for k in METRIC_NAMES] for u in units]
        x_norm = minmax_normalize(raw)
        mu, centers, iters_used = fcm(x_norm, self.c, self.m, self.iters, self.eps, self.seed)

        threshold = 1.0 / self.c
        rows: List[Dict[str, Any]] = []
        for i, unit in enumerate(units):
            significant = [k for k in range(self.c) if mu[i][k] >= threshold]
            dominant = max(range(self.c), key=lambda k: mu[i][k])
            rows.append({
                "name": unit["name"],
                "file": unit["file"],
                "line": unit["line"],
                "metrics": {k: round(float(unit[k]), 4) for k in METRIC_NAMES},
                "membership": [round(v, 4) for v in mu[i]],
                "significant": [f"C{k + 1}" for k in significant],
                "dominant": f"C{dominant + 1}",
                "n_significant": len(significant),
            })
        return {
            "experiment": "fuzzy_clustering",
            "params": {
                "c": self.c, "m": self.m, "seed": self.seed,
                "iters": iters_used, "eps": self.eps,
                "significant_threshold": threshold,
            },
            "metric_names": list(METRIC_NAMES),
            "n_units": len(rows),
            "units": rows,
            "centers": [[round(v, 4) for v in row] for row in centers],
            "multi_cluster_units": sum(1 for r in rows if r["n_significant"] >= 2),
            "all_cluster_units": sum(1 for r in rows if r["n_significant"] == self.c),
            "llm_used": False,
            "status": "success",
        }
