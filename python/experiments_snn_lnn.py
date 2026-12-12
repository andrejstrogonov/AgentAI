"""Exp 9: SNN/LNN context selectors for token-minimal prompt assembly.

Custom from-scratch (NumPy, no frameworks) spiking neural networks (SNN) and
liquid time-constant networks (LNN) rank project files for inclusion into the
LLM prompt. Whole files are selected, so every selected file stays parseable.
Quality is the Metrics-Tree visibility of the selected subset (hotspot recall,
top-10 cognitive coverage, function/CC visibility); the cost is the prompt-
token estimate of the assembled context. The experiment finds the model
combination that reaches a fixed quality floor with the fewest tokens.

Usage (from the python/ directory):
    python experiments_snn_lnn.py            # full grid
    python experiments_snn_lnn.py --quick    # reduced grid (smoke test)
"""

import argparse
import json
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ContextBuilder import ContextBuilder
from MetricsTree import MetricsTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "experiments" / "figures"

SEED = 7
RIDGE_LAMBDA = 1.0
HOTSPOT_WEIGHT = 0.6  # y = w * hotspot share + (1-w) * CC share
QUALITY_TOP_N = 10
FLOOR_PRIMARY = {"hotspot_recall_percent": 95.0, "top10_coverage_percent": 90.0}
FLOOR_SECONDARY = {"hotspot_recall_percent": 90.0, "top10_coverage_percent": 80.0}
RANDOM_BASELINE_SEEDS = 20

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
C_BLUE = "#2c6fbb"
C_RED = "#c2453f"
C_GRAY = "#8a8f98"
C_GREEN = "#3d8b5f"
C_ORANGE = "#d98e32"


def save_json(name: str, data) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    print(f"[OK] {path}")
    return path


def estimate_prompt_tokens(text: str) -> int:
    """Same deterministic local estimate as experiments.py: ceil(chars/4)."""
    return (len(text) + 3) // 4


def collect_production_view(destination: Path) -> Path:
    """Copy the production slice (19 files) exactly as article 2 defines it."""
    builder = ContextBuilder()
    view = destination / "AgentAI-production"
    view.mkdir(parents=True, exist_ok=True)
    for path in sorted(PYTHON_DIR.rglob("*.py")):
        if not path.is_file():
            continue
        rel = path.relative_to(PYTHON_DIR)
        if any(part in builder.ignore_dirs for part in rel.parts):
            continue
        if path.name.startswith("experiments"):
            continue
        if "tests" in rel.parts:
            continue
        try:
            if path.stat().st_size > builder.max_file_size:
                continue
        except OSError:
            continue
        target = view / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return view


# ======================================================================
# Cheap text-only features (no AST): the selector must not pay for analysis
# ======================================================================

FEATURE_NAMES = (
    "loc", "defs", "classes", "imports", "branch_density",
    "comment_share", "mean_line_len", "identifier_richness",
)

_DEF_RE = re.compile(r"\bdef\b")
_CLASS_RE = re.compile(r"\bclass\b")
_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s", re.MULTILINE)
_BRANCH_RE = re.compile(r"\b(?:if|elif|else|for|while|try|except|finally|with|match|case)\b")
_IDENT_RE = re.compile(r"\b[A-Za-z_]\w+\b")


def compute_features(text: str) -> list:
    lines = text.splitlines()
    loc = max(1, len(lines))
    branch_count = len(_BRANCH_RE.findall(text))
    ident = _IDENT_RE.findall(text)
    return [
        float(loc),
        float(len(_DEF_RE.findall(text))),
        float(len(_CLASS_RE.findall(text))),
        float(len(_IMPORT_RE.findall(text))),
        1000.0 * branch_count / loc,
        sum(1 for ln in lines if ln.lstrip().startswith("#")) / loc,
        sum(len(ln) for ln in lines) / loc,
        len(set(ident)) / max(1, len(ident)),
    ]


def min_max(values: np.ndarray) -> np.ndarray:
    lo, hi = values.min(axis=0), values.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return (values - lo) / span


# ======================================================================
# Custom neural units (from scratch, deterministic, fixed random weights)
# ======================================================================

def rate_encode(flat_rates: np.ndarray, steps: int, r_max: int) -> np.ndarray:
    """Deterministic rate coding: k = round(r*r_max) spikes spread over `steps` steps.

    Returns a (steps, n_channels) boolean train.
    """
    k = np.clip(np.rint(flat_rates * r_max).astype(int), 0, steps)
    t = np.arange(steps)
    train = ((t + 1)[None, :] * k[:, None] // steps) > (t[None, :] * k[:, None] // steps)
    return train.T


class LIFRate:
    """Leaky integrate-and-fire SNN, rate-coded input; state = spike counts."""

    def __init__(self, n_in, hidden=8, v_th=1.0, leak=0.2, r_max=32, steps=32, seed=SEED):
        rs = np.random.RandomState(seed)
        self.w_in = rs.randn(n_in, hidden) * 0.5
        self.hidden, self.v_th, self.leak, self.r_max, self.steps = hidden, v_th, leak, r_max, steps

    def run(self, features: np.ndarray) -> np.ndarray:
        n = features.shape[0]
        states = np.zeros((n, self.hidden))
        for i in range(n):
            spikes = rate_encode(features[i], self.steps, self.r_max)  # (steps, n_in)
            v = np.zeros(self.hidden)
            counts = np.zeros(self.hidden)
            for t in range(self.steps):
                v = (1.0 - self.leak) * v + spikes[t] @ self.w_in
                fired = v >= self.v_th
                counts += fired
                v[fired] -= self.v_th
                np.clip(v, 0.0, None, out=v)
            states[i] = counts
        return states


class SNNTemporal:
    """First-spike-time coding: feature value maps to spike latency; state =
    first-spike times and spike counts of the hidden LIF layer."""

    def __init__(self, n_in, hidden=8, steps=32, v_th=1.0, seed=SEED):
        rs = np.random.RandomState(seed + 1)
        self.w_in = rs.randn(n_in, hidden) * 0.5
        self.hidden, self.steps, self.v_th = hidden, steps, v_th

    def run(self, features: np.ndarray) -> np.ndarray:
        n = features.shape[0]
        states = np.zeros((n, 2 * self.hidden))
        for i in range(n):
            latency = np.rint((1.0 - features[i]) * (self.steps - 1)).astype(int)
            spikes = np.zeros((self.steps, len(latency)))
            spikes[latency, np.arange(len(latency))] = 1.0
            v = np.zeros(self.hidden)
            first = np.full(self.hidden, float(self.steps))
            counts = np.zeros(self.hidden)
            for t in range(self.steps):
                v = 0.8 * v + spikes[t] @ self.w_in
                fired = v >= self.v_th
                counts += fired
                first[fired & (first == self.steps)] = t
                v[fired] -= self.v_th
                np.clip(v, 0.0, None, out=v)
            states[i] = np.concatenate([(self.steps - first) / self.steps, counts / self.steps])
        return states


class Izhikevich:
    """Izhikevich neurons driven by rate-coded input; state = spike counts."""

    def __init__(self, n_in, size=8, i0=1.0, regular=True, steps=32, seed=SEED):
        rs = np.random.RandomState(seed + 2)
        self.w_in = rs.randn(n_in, size) * 0.5
        if regular:
            self.a, self.b, self.c, self.d = 0.02, 0.2, -65.0, 8.0
        else:  # resonator
            self.a, self.b, self.c, self.d = 0.1, 0.26, -63.0, 2.0
        self.size, self.i0, self.steps = size, i0, steps

    def run(self, features: np.ndarray) -> np.ndarray:
        n = features.shape[0]
        states = np.zeros((n, self.size))
        for i in range(n):
            spikes = rate_encode(features[i], self.steps, 16)
            v = np.full(self.size, -65.0)
            u = self.b * v
            counts = np.zeros(self.size)
            for t in range(self.steps):
                current = self.i0 * (spikes[t] @ self.w_in)
                v += 0.04 * v * v + 5.0 * v + 140.0 - u + current
                fired = v >= 30.0
                counts += fired
                v[fired] = self.c
                u = u + self.a * (self.b * v - u)
            states[i] = counts
        return states


class LiquidLNN:
    """Liquid time-constant network (LTC), Euler-discretised:

        h(t+1) = h(t) + dt * ( -h(t) + tanh(A h + B x + b) ) / tau(h, x)
        tau(h, x) = tau0 + tau1 * sigmoid(c_tau . [h, x])

    untrained liquid; state = concat(h_final, h_mean).
    """

    def __init__(self, n_in, hidden=8, tau0=1.0, tau1=0.5, steps=32, seed=SEED):
        rs = np.random.RandomState(seed + 3)
        self.a = rs.randn(hidden, hidden) * 0.3
        np.fill_diagonal(self.a, 0.0)
        self.b = rs.randn(n_in, hidden) * 0.5
        self.bias = rs.randn(hidden) * 0.1
        self.c_tau = rs.randn(hidden + n_in) * 0.5
        self.hidden, self.tau0, self.tau1, self.steps = hidden, tau0, tau1, steps

    def run(self, features: np.ndarray) -> np.ndarray:
        n = features.shape[0]
        dt = 1.0 / self.steps
        states = np.zeros((n, 2 * self.hidden))
        for i in range(n):
            x = features[i]
            h = np.zeros(self.hidden)
            acc = np.zeros(self.hidden)
            for _ in range(self.steps):
                z = np.concatenate([h, x])
                tau = self.tau0 + self.tau1 * (1.0 / (1.0 + np.exp(-self.c_tau @ z)))
                h = h + dt * (-h + np.tanh(self.a.T @ h + self.b.T @ x + self.bias)) / tau
                acc += h
            states[i] = np.concatenate([h, acc / self.steps])
        return states


def cascade_snn_lnn(features: np.ndarray, tau0: float, hidden_lnn=8) -> np.ndarray:
    """SNN spike trains feed the liquid: LNN integrates LIF spike trains."""
    lif = LIFRate(features.shape[1], hidden=16, v_th=1.0, r_max=32)
    n = features.shape[0]
    dt = 1.0 / lif.steps
    lnn = LiquidLNN(lif.hidden, hidden=hidden_lnn, tau0=tau0)
    states = np.zeros((n, 2 * hidden_lnn))
    for i in range(n):
        spikes = rate_encode(features[i], lif.steps, lif.r_max)  # (T, n_in)
        v = np.zeros(lif.hidden)
        trains = np.zeros((lif.steps, lif.hidden))
        for t in range(lif.steps):
            v = 0.8 * v + spikes[t] @ lif.w_in
            fired = v >= lif.v_th
            trains[t] = fired.astype(float)
            v[fired] -= lif.v_th
            np.clip(v, 0.0, None, out=v)
        h = np.zeros(hidden_lnn)
        acc = np.zeros(hidden_lnn)
        for t in range(lnn.steps):
            z = np.concatenate([h, trains[t]])
            tau = lnn.tau0 + lnn.tau1 * (1.0 / (1.0 + np.exp(-lnn.c_tau @ z)))
            h = h + dt * (-h + np.tanh(lnn.a.T @ h + lnn.b.T @ trains[t] + lnn.bias)) / tau
            acc += h
        states[i] = np.concatenate([h, acc / lnn.steps])
    return states


def cascade_lnn_snn(features: np.ndarray, tau0: float, hidden_snn=8) -> np.ndarray:
    """Liquid hidden trajectories are rate-encoded into a LIF readout."""
    lnn = LiquidLNN(features.shape[1], hidden=8, tau0=tau0)
    lif = LIFRate(8, hidden=hidden_snn, v_th=1.0, r_max=32)
    n = features.shape[0]
    dt = 1.0 / lnn.steps
    states = np.zeros((n, hidden_snn))
    trajectories = np.zeros((n, lnn.steps, 8))
    for i in range(n):
        x = features[i]
        h = np.zeros(8)
        for t in range(lnn.steps):
            z = np.concatenate([h, x])
            tau = lnn.tau0 + lnn.tau1 * (1.0 / (1.0 + np.exp(-lnn.c_tau @ z)))
            h = h + dt * (-h + np.tanh(lnn.a.T @ h + lnn.b.T @ x + lnn.bias)) / tau
            trajectories[i, t] = h
    lo = trajectories.min(axis=(0, 1))
    hi = trajectories.max(axis=(0, 1))
    span = np.where(hi > lo, hi - lo, 1.0)
    norm = (trajectories - lo) / span  # (n, T, 8) in [0,1]
    for i in range(n):
        v = np.zeros(hidden_snn)
        counts = np.zeros(hidden_snn)
        for t in range(lnn.steps):
            rates = norm[i, t]
            k = np.rint(rates * lif.r_max).astype(int)
            spike = ((t * k) // lnn.steps) < (((t + 1) * k) // lnn.steps)
            v = 0.8 * v + spike.astype(float) @ lif.w_in
            fired = v >= lif.v_th
            counts += fired
            v[fired] -= lif.v_th
            np.clip(v, 0.0, None, out=v)
        states[i] = counts
    return states


# ======================================================================
# Ridge readout with leave-one-file-out predictions
# ======================================================================

def ridge_fit(z: np.ndarray, y: np.ndarray, lam=RIDGE_LAMBDA) -> np.ndarray:
    d = z.shape[1]
    return np.linalg.solve(z.T @ z + lam * np.eye(d), z.T @ y)


def loo_scores(states: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Leave-one-out ridge predictions: file i is scored by a readout trained on the other files."""
    n = len(y)
    scores = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mu, sd = states[mask].mean(axis=0), states[mask].std(axis=0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        z_train = (states[mask] - mu) / sd
        w = ridge_fit(z_train, y[mask])
        scores[i] = ((states[i] - mu) / sd) @ w
    return scores


def fused_scores(all_states: dict, y: np.ndarray, names: tuple) -> np.ndarray:
    """Mean of standardized LOO scores of the listed models."""
    total = np.zeros(len(y))
    for name in names:
        s = loo_scores(all_states[name], y)
        total += (s - s.mean()) / (s.std() or 1.0)
    return total / len(names)


# ======================================================================
# Full-project reference data (the ground truth of the selection task)
# ======================================================================

def project_reference(view: Path):
    tree = MetricsTree.build(view)
    functions = list(tree._iter_functions())
    hotspots = tree.hotspots(top=10 ** 9)
    files = sorted(node.path for node in tree.root.children)
    hot_by_file = Counter(h["path"] for h in hotspots)
    cc_by_file = {p: int(node.metrics.get("cyclomatic", 0))
                  for node in tree.root.children for p in [node.path]}
    func_by_file = Counter(f.path for f in functions)
    total_hot = sum(hot_by_file.values())
    total_cc = sum(cc_by_file.values())
    top10 = sorted(functions, key=lambda f: (-f.metrics["cognitive"], f.qualified))[:QUALITY_TOP_N]
    top10_paths = {f.path for f in top10}
    y = np.array([HOTSPOT_WEIGHT * hot_by_file.get(p, 0) / total_hot
                  + (1 - HOTSPOT_WEIGHT) * cc_by_file.get(p, 0) / total_cc for p in files])
    return {
        "tree": tree, "files": files, "hot_by_file": hot_by_file,
        "cc_by_file": cc_by_file, "func_by_file": func_by_file,
        "total_hot": total_hot, "total_cc": total_cc,
        "top10_paths": top10_paths, "y": y,
        "total_functions": len(functions),
        "total_hotspots": len(hotspots),
    }


# ======================================================================
# Prompt assembly (mirrors ContextBuilder.build_prompt_context, subset of files)
# ======================================================================

def assemble_prompt(builder: ContextBuilder, chunks: dict, selected: set) -> str:
    parts = [
        "=== PROJECT ANALYSIS ===\n",
        f"Project: {chunks['metadata'].get('project_name', 'Unknown')}\n",
        f"Type: {chunks['metadata'].get('project_type', 'Unknown')}\n\n",
        "=== PROJECT STRUCTURE ===\n",
        chunks["tree_structure"],
        "\n=== FILE CONTENTS ===\n",
    ]
    for rel_path, content in chunks["file_contents"].items():
        if rel_path not in selected:
            continue
        parts.append(f"\n--- START: {rel_path} ---\n")
        parts.append(content[:builder.max_file_chars])
        parts.append(f"\n--- END: {rel_path} ---\n")
    if chunks["readme"]:
        parts.append(f"\n=== README ===\n{chunks['readme'][:2000]}\n")
    return "".join(parts)


# ======================================================================
# Selection experiment
# ======================================================================

def greedy_select(order, file_tokens: dict, budget: int) -> set:
    used, selected = 0, set()
    for path in order:
        cost = file_tokens[path]
        if used + cost <= budget:
            selected.add(path)
            used += cost
    return selected


def quality_of(selected: set, ref: dict) -> dict:
    hot = sum(ref["hot_by_file"].get(p, 0) for p in selected)
    cc = sum(ref["cc_by_file"].get(p, 0) for p in selected)
    funcs = sum(ref["func_by_file"].get(p, 0) for p in selected)
    top = sum(1 for p in ref["top10_paths"] if p in selected)
    pct = lambda part, whole: round(100.0 * part / whole, 1) if whole else 0.0
    return {
        "hotspot_recall_percent": pct(hot, ref["total_hot"]),
        "top10_coverage_percent": pct(top, QUALITY_TOP_N),
        "visibility_functions_percent": pct(funcs, ref["total_functions"]),
        "visibility_cc_percent": pct(cc, ref["total_cc"]),
        "files_selected": len(selected),
    }


def meets_floor(q: dict, floor: dict) -> bool:
    return all(q[key] >= value for key, value in floor.items())


def sweep_budgets(order, ref: dict, file_tokens: dict, full_tokens: int,
                  cache: dict, step: int = 500) -> list:
    rows = []
    budgets = range(step, full_tokens + step, step)
    for budget in budgets:
        selected = greedy_select(order, file_tokens, budget)
        key = frozenset(selected)
        if key not in cache:
            cache[key] = quality_of(selected, ref)
        q = cache[key]
        rows.append({
            "budget_tokens": budget,
            "files_selected": len(selected),
            **q,
        })
    return rows


def min_tokens_for_floor(rows: list, floor: dict) -> int | None:
    for row in rows:
        if meets_floor(row, floor):
            return row["budget_tokens"]
    return None


# ======================================================================
# Main
# ======================================================================

def main(quick: bool = False):
    with tempfile.TemporaryDirectory(prefix="agentai_snn_lnn_") as tmp:
        view = collect_production_view(Path(tmp))
        ref = project_reference(view)
        builder = ContextBuilder(max_file_chars=10 ** 9)  # whole files, no truncation
        chunks = builder.build_project_context(str(view))
        full_prompt = builder.build_prompt_context(str(view))
        full_tokens = estimate_prompt_tokens(full_prompt)
        file_tokens = {path: estimate_prompt_tokens(chunks["file_contents"][path])
                       for path in ref["files"]}

        print(f"production slice: {len(ref['files'])} files, "
              f"full prompt {full_tokens} tokens, "
              f"{ref['total_functions']} functions, "
              f"{ref['total_hotspots']} hotspot pairs")

        raw_features = np.array([compute_features(chunks["file_contents"][p])
                                 for p in ref["files"]])
        features = min_max(raw_features)
        y = ref["y"]

        # ------------------------------------------------------------ models
        if quick:
            variants = {
                "snn_rate_v1.0_r32_h16": LIFRate(features.shape[1], hidden=16, v_th=1.0, r_max=32),
                "lnn_tau1.0_h16": LiquidLNN(features.shape[1], hidden=16, tau0=1.0),
                "oracle": None, "anti_oracle": None, "random_mean": None,
            }
        else:
            variants = {}
            for v_th in (0.5, 1.0):
                for r_max in (16, 32):
                    for hidden in (8, 16):
                        variants[f"snn_rate_v{v_th}_r{r_max}_h{hidden}"] = LIFRate(
                            features.shape[1], hidden=hidden, v_th=v_th, r_max=r_max)
            for steps in (16, 32):
                for hidden in (8, 16):
                    variants[f"snn_temp_t{steps}_h{hidden}"] = SNNTemporal(
                        features.shape[1], hidden=hidden, steps=steps)
            for i0 in (0.5, 1.0):
                for kind, tag in ((True, "reg"), (False, "res")):
                    variants[f"snn_izh_i{i0}_{tag}"] = Izhikevich(
                        features.shape[1], i0=i0, regular=kind)
            for tau0 in (0.5, 1.0, 2.0):
                for hidden in (8, 16):
                    variants[f"lnn_tau{tau0}_h{hidden}"] = LiquidLNN(
                        features.shape[1], hidden=hidden, tau0=tau0)
            for tau0 in (0.5, 1.0, 2.0):
                variants[f"cas_snn_lnn_tau{tau0}"] = ("cas_snn_lnn", tau0)
            for tau0 in (0.5, 1.0, 2.0):
                variants[f"cas_lnn_snn_tau{tau0}"] = ("cas_lnn_snn", tau0)
            variants["fuse_snn_lnn"] = ("fuse", ("snn_rate_v1.0_r32_h16", "lnn_tau1.0_h16"))
            variants["oracle"] = None
            variants["anti_oracle"] = None
            variants["random_mean"] = None

        cache: dict = {}
        results = []
        for name, model in variants.items():
            started = time.perf_counter()
            if name == "oracle":
                scores = y
            elif name == "anti_oracle":
                scores = -y
            elif name == "random_mean":
                rng_scores = []
                for seed in range(RANDOM_BASELINE_SEEDS):
                    rng_scores.append(np.random.RandomState(100 + seed).rand(len(y)))
                scores = np.mean(rng_scores, axis=0)
            elif isinstance(model, tuple):
                kind, param = model
                if kind == "cas_snn_lnn":
                    states = cascade_snn_lnn(features, tau0=param)
                elif kind == "cas_lnn_snn":
                    states = cascade_lnn_snn(features, tau0=param)
                else:
                    states = None
                    scores = fused_scores({
                        n: variants[n].run(features) if not isinstance(variants[n], tuple) else None
                        for n in param}, y, param)
                if states is not None:
                    scores = loo_scores(states, y)
            else:
                states = model.run(features)
                scores = loo_scores(states, y)
            elapsed = time.perf_counter() - started

            order = [ref["files"][i] for i in np.argsort(-scores, kind="stable")]
            rows = sweep_budgets(order, ref, file_tokens, full_tokens, cache)
            entry = {
                "model": name,
                "ranking": order,
                "scores": {p: round(float(s), 6) for p, s in zip(ref["files"], scores)},
                "y_true": {p: round(float(v), 6) for p, v in zip(ref["files"], y)},
                "rows": rows,
                "score_seconds": round(elapsed, 4),
                "min_tokens_primary": min_tokens_for_floor(rows, FLOOR_PRIMARY),
                "min_tokens_secondary": min_tokens_for_floor(rows, FLOOR_SECONDARY),
                "min_tokens_full_hotspots": min_tokens_for_floor(
                    rows, {"hotspot_recall_percent": 100.0, "top10_coverage_percent": 0.0}),
            }
            for floor_name in ("primary", "secondary"):
                tokens = entry[f"min_tokens_{floor_name}"]
                if tokens is not None:
                    row = next(r for r in rows if r["budget_tokens"] == tokens)
                    entry[f"quality_at_{floor_name}"] = row
            results.append(entry)
            print(f"  {name:<28} primary {str(entry['min_tokens_primary']):>6}  "
                  f"secondary {str(entry['min_tokens_secondary']):>6}  "
                  f"({elapsed:.3f} s)")

        # full-context reference row
        full_q = quality_of(set(ref["files"]), ref)
        results.append({
            "model": "full_context", "ranking": list(ref["files"]),
            "scores": {}, "y_true": {}, "rows": [{
                "budget_tokens": full_tokens, "files_selected": len(ref["files"]), **full_q}],
            "score_seconds": 0.0,
            "min_tokens_primary": full_tokens, "min_tokens_secondary": full_tokens,
            "min_tokens_full_hotspots": full_tokens,
            "quality_at_primary": {"budget_tokens": full_tokens, **full_q},
            "quality_at_secondary": {"budget_tokens": full_tokens, **full_q},
        })

        neural = [r for r in results if r["model"] not in
                  ("oracle", "anti_oracle", "random_mean", "full_context")]
        # deterministic tie-break: strict floor first, then relaxed floor, then name
        winner = min(neural, key=lambda r: (
            r["min_tokens_primary"] if r["min_tokens_primary"] is not None else 10 ** 9,
            r["min_tokens_secondary"] if r["min_tokens_secondary"] is not None else 10 ** 9,
            r["model"],
        ))
        oracle_row = next(r for r in results if r["model"] == "oracle")

        data = {
            "experiment": "snn_lnn_context_selection",
            "seed": SEED,
            "ridge_lambda": RIDGE_LAMBDA,
            "hotspot_weight": HOTSPOT_WEIGHT,
            "feature_names": list(FEATURE_NAMES),
            "files": ref["files"],
            "file_tokens": file_tokens,
            "full_prompt_tokens": full_tokens,
            "total_functions": ref["total_functions"],
            "total_hotspots": ref["total_hotspots"],
            "total_cc": ref["total_cc"],
            "floors": {"primary": FLOOR_PRIMARY, "secondary": FLOOR_SECONDARY},
            "token_estimate": "ceil(characters / 4); prompt tokens only",
            "results": results,
            "winner": {
                "model": winner["model"],
                "min_tokens_primary": winner["min_tokens_primary"],
                "savings_vs_full_percent": round(
                    100.0 * (1.0 - winner["min_tokens_primary"] / full_tokens), 1),
                "oracle_min_tokens_primary": oracle_row["min_tokens_primary"],
            },
        }
        save_json("exp9_snn_lnn.json", data)
        print(f"  winner: {winner['model']} at {winner['min_tokens_primary']} tokens "
              f"(oracle {oracle_row['min_tokens_primary']}, full {full_tokens})")

        make_figures(data, ref, features, y)


# ======================================================================
# Figures
# ======================================================================

def make_figures(data: dict, ref: dict, features: np.ndarray, y: np.ndarray):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    full_tokens = data["full_prompt_tokens"]

    # ---- fig13: quality vs tokens ------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    groups = {
        "SNN (rate LIF)": ("snn_rate", C_BLUE, "-"),
        "SNN (temporal / Izhikevich)": ("snn_temp", C_GREEN, "-"),
        "Izhikevich": ("snn_izh", "#7a4ea3", "-"),
        "LNN (liquid)": ("lnn_tau", C_ORANGE, "-"),
        "SNN->LNN / LNN->SNN": ("cas_", C_RED, "--"),
    }
    for label, (prefix, color, ls) in groups.items():
        members = [r for r in data["results"] if r["model"].startswith(prefix)]
        for r in members:
            xs = [row["budget_tokens"] / 1000.0 for row in r["rows"]]
            ax1.plot(xs, [row["hotspot_recall_percent"] for row in r["rows"]],
                     ls, color=color, alpha=0.55, lw=1.0)
            ax2.plot(xs, [row["top10_coverage_percent"] for row in r["rows"]],
                     ls, color=color, alpha=0.55, lw=1.0)
        if members:
            ax1.plot([], [], ls, color=color, label=f"{label} (n={len(members)})")
            ax2.plot([], [], ls, color=color, label=f"{label} (n={len(members)})")
    oracle = next(r for r in data["results"] if r["model"] == "oracle")
    rnd = next(r for r in data["results"] if r["model"] == "random_mean")
    for ax, metric in ((ax1, "hotspot_recall_percent"), (ax2, "top10_coverage_percent")):
        xs = [row["budget_tokens"] / 1000.0 for row in oracle["rows"]]
        ax.plot(xs, [row[metric] for row in oracle["rows"]], color="k", lw=2.0,
                label="oracle (upper bound)")
        xs = [row["budget_tokens"] / 1000.0 for row in rnd["rows"]]
        ax.plot(xs, [row[metric] for row in rnd["rows"]], ":", color=C_GRAY, lw=2.0,
                label="random (mean of 20)")
        ax.axvline(full_tokens / 1000.0, color=C_GRAY, ls="--", lw=1.0)
        ax.set_xlabel("prompt tokens, thousand")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax1.set_ylabel("hotspot recall, %")
    ax1.set_title("(a) Hotspot recall vs token budget")
    ax1.set_ylim(-3, 105)
    ax2.set_ylabel("top-10 cognitive coverage, %")
    ax2.set_title("(b) Top-10 cognitive coverage vs token budget")
    ax2.set_ylim(-3, 105)
    fig.suptitle("Quality of the neural file selection vs prompt-token budget", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig13_snn_lnn_quality.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig14: minimal tokens to the quality floor -------------------
    neural = [r for r in data["results"] if r["model"] not in
              ("oracle", "anti_oracle", "random_mean", "full_context")]
    neural.sort(key=lambda r: r["min_tokens_primary"] if r["min_tokens_primary"] is not None
                else 10 ** 9)
    labels = [r["model"] for r in neural]
    values = [r["min_tokens_primary"] / 1000.0 if r["min_tokens_primary"] is not None
              else full_tokens / 1000.0 for r in neural]
    colors = [C_RED if r["min_tokens_primary"] == data["winner"]["min_tokens_primary"]
              and r["model"] == data["winner"]["model"] else C_BLUE for r in neural]
    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.32 * len(labels) + 1.5)))
    ax.barh(range(len(labels)), values, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("minimal prompt tokens to the quality floor, thousand")
    ax.set_title(f"Minimal tokens for hotspot recall >= "
                 f"{FLOOR_PRIMARY['hotspot_recall_percent']:.0f}% and top-10 coverage >= "
                 f"{FLOOR_PRIMARY['top10_coverage_percent']:.0f}%")
    ax.axvline(oracle_row_tokens(data) / 1000.0, color="k", ls="--", lw=1.4,
               label=f"oracle ({oracle_row_tokens(data)} tokens)")
    ax.axvline(full_tokens / 1000.0, color=C_GRAY, ls=":", lw=1.4,
               label=f"full context ({full_tokens} tokens)")
    for i, v in enumerate(values):
        ax.text(v + 0.3, i, f"{v:.1f}k", va="center", fontsize=7.5, color="#444444")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig14_snn_lnn_min_tokens.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig15: winner diagnostics ------------------------------------
    winner = next(r for r in data["results"] if r["model"] == data["winner"]["model"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8),
                                   gridspec_kw={"width_ratios": [1, 1.4]})
    pred = np.array([winner["scores"][p] for p in ref["files"]])
    ax1.scatter(y, pred, s=42, color=C_BLUE, alpha=0.85)
    for p, xi, yi in zip(ref["files"], y, pred):
        if p in winner["ranking"][:winner["quality_at_primary"]["files_selected"]]:
            ax1.annotate(Path(p).stem, (xi, yi), fontsize=7, color="#333333",
                         xytext=(3, 3), textcoords="offset points")
    corr = np.corrcoef(y, pred)[0, 1]
    ax1.set_xlabel("true importance (hotspot/CC mix)")
    ax1.set_ylabel("LOO predicted score")
    ax1.set_title(f"(a) {winner['model']}: prediction vs truth (r = {corr:.2f})")
    ax1.spines[["top", "right"]].set_visible(False)

    show = [winner] + [r for r in neural if r is not winner][:7]
    selected = set()
    for r in show:
        at = r["min_tokens_primary"]
        row = next((row for row in r["rows"] if row["budget_tokens"] == at), None)
        count = row["files_selected"] if row else 0
        for p in r["ranking"][:count]:
            selected.add(p)
    ordered_files = sorted(selected)
    matrix = []
    for r in show:
        at = r["min_tokens_primary"]
        row = next((row for row in r["rows"] if row["budget_tokens"] == at), None)
        count = row["files_selected"] if row else 0
        chosen = set(r["ranking"][:count])
        matrix.append([1 if p in chosen else 0 for p in ordered_files])
    ax2.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax2.set_yticks(range(len(show)))
    ax2.set_yticklabels([r["model"] for r in show], fontsize=7.5)
    ax2.set_xticks(range(len(ordered_files)))
    ax2.set_xticklabels([Path(p).stem for p in ordered_files], rotation=75, fontsize=7)
    ax2.set_title("(b) Files selected at each model's floor budget")
    fig.tight_layout()
    out = FIGURES_DIR / "fig15_snn_lnn_selection.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")


def oracle_row_tokens(data: dict) -> int:
    oracle = next(r for r in data["results"] if r["model"] == "oracle")
    return oracle["min_tokens_primary"] or data["full_prompt_tokens"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="reduced grid (smoke test)")
    args = parser.parse_args()
    main(quick=args.quick)
