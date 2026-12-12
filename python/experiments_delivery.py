"""Exp 12: delivery acceleration on a release pipeline (Jenkins -> Velopack ->
Nexus -> Komodo -> Prometheus/Grafana): reinforcement learning versus its
competitors.

The delivery policy of a desktop app release pipeline (Python + PyQt, packaged
with Velopack) is tuned by five alignment methods sharing one simulated
pipeline and one token meter:

  * rl_q        - tabular Q-learning (reinforcement learning, reference);
  * ga          - genetic algorithm (evolutionary search);
  * nelder_mead - classical direct optimization (Nelder-Mead simplex);
  * bc          - behavioral cloning (imitation learning from an expert);
  * es          - OpenAI-style evolution strategies (modern gradient-free
                  alignment).

Every evaluation runs one batch of releases through the simulated pipeline.
Language-model calls are not performed: tokens are estimated deterministically
from the assembled prompt sizes (ceil(chars/4), as in articles 1-5).

Usage (from the python/ directory):
    python experiments_delivery.py
"""

import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "experiments" / "figures"

SEEDS = [7, 8, 9]          # alignment seeds (stability runs)
EVALS = 30                 # alignment budget, release batches
BATCH = 10                 # releases per evaluation batch
VERIFY_EVALS = 3           # fresh batches for the final re-evaluation
VERIFY_SEED = 1000         # base seed of the verification batches

LEAD_FLOOR = 35.0          # minutes, mean lead time to reach
SUCCESS_FLOOR = 0.90       # share of delivered releases
ESCAPE_FLOOR = 0.05        # share of escaped regressions

# prompt sizes, characters; tokens = ceil(chars/4), as in articles 1-5
DIGEST_CHARS = 10400       # pipeline digest + release notes per release
REPAIR_CHARS = 5600        # failure log + fix per repair attempt
CANARY_CHARS = 1600        # canary feedback digest per release
DIGEST_TOKENS = math.ceil(DIGEST_CHARS / 4)
REPAIR_TOKENS = math.ceil(REPAIR_CHARS / 4)
CANARY_TOKENS = math.ceil(CANARY_CHARS / 4)

CANARY_LEVELS = [0, 5, 20, 50]
THETA_DIM = 4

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
C_PURPLE = "#7a5fa0"


# ======================================================================
# Pipeline simulator
# ======================================================================

def knobs(theta) -> dict:
    """Map a continuous policy theta in [0,1]^4 to pipeline knobs."""
    theta = np.clip(np.asarray(theta, dtype=float), 0.0, 1.0)
    return {
        "cache": int(np.round(theta[0] * 2)),                  # 0, 1, 2
        "shards": 2 ** int(np.round(theta[1] * 3)),            # 1, 2, 4, 8
        "canary": CANARY_LEVELS[int(np.round(theta[2] * 3))],  # 0..50 %
        "repair": int(np.round(theta[3] * 2)),                 # 0, 1, 2
    }


def describe(k: dict) -> str:
    return (f"cache={k['cache']} executors={k['shards']} "
            f"canary={k['canary']}% repair={k['repair']}")


DEFAULT_THETA = [0.0, 0.0, 0.0, 0.5]  # no cache, 1 executor, no canary, 1 repair


def run_release(k: dict, rng) -> dict:
    """Simulate one release through the pipeline; return its outcomes."""
    lead = (12 - 3.5 * k["cache"]) + 18.0 * (0.28 + 0.72 / k["shards"]) \
        + 4.0 + 3.0 + 6.0 + 0.2 * k["canary"]
    toks = DIGEST_TOKENS + (CANARY_TOKENS if k["canary"] > 0 else 0)
    flaked, unresolved = False, False
    for p_flake in (0.08, 0.12):              # Jenkins stage flakes
        if rng.random() < p_flake:
            flaked = True
            for _ in range(k["repair"]):
                toks += REPAIR_TOKENS
                lead += 5.0
                if rng.random() < 0.65:
                    break
            else:
                unresolved = True
    p_reg = 0.06 if k["cache"] == 2 else 0.04  # stale-cache regressions
    regressed = rng.random() < p_reg
    caught = regressed and rng.random() < min(0.95, 1.6 * k["canary"] / 100.0)
    escaped = regressed and not caught
    if caught:
        lead += 8.0
    if escaped:
        lead += 15.0
    return {"lead": lead, "tokens": toks,
            "outcome": 2 if unresolved else (3 if escaped else
                                             (1 if flaked else 0)),
            "delivered": not (unresolved or escaped), "escaped": escaped}


def run_batch(theta, seed: int) -> dict:
    """Run one batch of releases with a fixed policy."""
    k = knobs(theta)
    rng = np.random.default_rng(seed)
    releases = [run_release(k, rng) for _ in range(BATCH)]
    return aggregate(releases)


def aggregate(releases: list) -> dict:
    lead = float(np.mean([r["lead"] for r in releases]))
    success = float(np.mean([r["delivered"] for r in releases]))
    escape_rate = float(np.mean([r["escaped"] for r in releases]))
    return {"lead": lead, "success": success, "escape_rate": escape_rate,
            "tokens": sum(r["tokens"] for r in releases),
            "last_outcomes": [r["outcome"] for r in releases]}


def fitness(lead: float, success: float, escape_rate: float) -> float:
    return (lead + 600.0 * max(0.0, SUCCESS_FLOOR - success)
            + 600.0 * max(0.0, escape_rate - ESCAPE_FLOOR))


def fitness_of(batch: dict) -> float:
    return fitness(batch["lead"], batch["success"], batch["escape_rate"])


def meets_floor(lead: float, success: float, escape_rate: float) -> bool:
    return (lead <= LEAD_FLOOR and success >= SUCCESS_FLOOR
            and escape_rate <= ESCAPE_FLOOR)


def eval_seed(seed: int, index: int) -> int:
    return 10_000 * seed + 97 * index


def confirm(best_theta, seed: int, evals: int, tokens_total: int):
    """Fresh confirmation batch of the best config (verified early stop).

    Returns (ok, batch, evals, tokens_total)."""
    batch = run_batch(best_theta, eval_seed(seed, 500 + evals))
    ok = meets_floor(batch["lead"], batch["success"], batch["escape_rate"])
    return ok, batch, evals + 1, tokens_total + batch["tokens"]


# ======================================================================
# Method 1: tabular Q-learning (RL)
# ======================================================================

def q_actions() -> list:
    actions = []
    for cache in (0.5, 1.0):
        for shards in (2.0 / 3.0, 1.0):
            for canary in (0.2, 2.0 / 3.0, 1.0):
                for repair in (0.5, 1.0):
                    actions.append([cache, shards, canary, repair])
    return actions


def optimize_qlearning(seed: int):
    actions = q_actions()
    q = np.zeros((4, len(actions)))
    rng = np.random.default_rng(seed)
    eps0, alpha = 0.35, 0.2
    history, best, converged_at = [], None, None
    tokens_total, confirmed_fit = 0, None
    for step in range(EVALS):
        brng = np.random.default_rng(eval_seed(seed, step))
        state, toks = 0, 0
        leads, delivered, escaped, counts = [], [], [], np.zeros(len(actions))
        for _ in range(BATCH):
            if rng.random() < eps0 * (0.85 ** step):
                a = int(rng.integers(len(actions)))
            else:
                a = int(np.argmin(q[state]))
            counts[a] += 1
            rel = run_release(knobs(actions[a]), brng)
            reward = -(rel["lead"] + 600.0 * (1.0 - rel["delivered"]))
            q[state, a] += alpha * (reward - q[state, a])
            state = rel["outcome"]
            toks += rel["tokens"]
            leads.append(rel["lead"])
            delivered.append(rel["delivered"])
            escaped.append(rel["escaped"])
        tokens_total += toks
        lead = float(np.mean(leads))
        success = float(np.mean(delivered))
        esc = float(np.mean(escaped))
        fit = fitness(lead, success, esc)
        if best is None or fit < best["fit"]:
            best = {"fit": fit, "theta": actions[int(np.argmax(counts))],
                    "lead": lead, "success": success, "escape_rate": esc}
        history.append({"eval": step + 1, "lead": round(lead, 2),
                        "success": round(100 * success, 1),
                        "escape_rate": round(100 * esc, 1), "tokens": toks,
                        "best": round(best["lead"], 2)})
        if meets_floor(best["lead"], best["success"], best["escape_rate"]) \
                and (confirmed_fit is None or best["fit"] < confirmed_fit):
            ok, conf, evals_done, tokens_total = confirm(
                best["theta"], seed, step + 1, tokens_total)
            history.append({"eval": evals_done, "lead": round(conf["lead"], 2),
                            "success": round(100 * conf["success"], 1),
                            "escape_rate": round(100 * conf["escape_rate"], 1),
                            "tokens": conf["tokens"],
                            "best": round(min(best["lead"], conf["lead"]), 2),
                            "phase": "confirm"})
            if ok:
                converged_at = evals_done
                break
            confirmed_fit = best["fit"]
    return {"method": "rl_q", "history": history,
            "best_theta": best["theta"], "converged_at": converged_at,
            "tokens_total": tokens_total}


# ======================================================================
# Method 2: genetic algorithm (evolutionary search)
# ======================================================================

def optimize_ga(seed: int, pop_size: int = 6, generations: int = 5):
    rng = np.random.default_rng(seed + 1)
    pop = [rng.uniform(0.15, 0.95, THETA_DIM) for _ in range(pop_size)]
    history, best, converged_at = [], None, None
    evals, tokens_total = 0, 0
    confirmed_fit = None
    for _ in range(generations):
        scored = []
        for theta in pop:
            batch = run_batch(theta, eval_seed(seed, evals))
            evals += 1
            tokens_total += batch["tokens"]
            scored.append((fitness_of(batch), np.asarray(theta, float), batch))
        scored.sort(key=lambda t: t[0])
        if best is None or scored[0][0] < best[0]:
            best = scored[0]
        history.append({"eval": evals, "lead": round(scored[0][2]["lead"], 2),
                        "success": round(100 * scored[0][2]["success"], 1),
                        "escape_rate": round(100 * scored[0][2]["escape_rate"], 1),
                        "tokens": tokens_total,
                        "best": round(best[2]["lead"], 2)})
        if meets_floor(best[2]["lead"], best[2]["success"],
                       best[2]["escape_rate"]) \
                and (confirmed_fit is None or best[0] < confirmed_fit):
            ok, conf, evals, tokens_total = confirm(best[1], seed, evals,
                                                    tokens_total)
            if fitness_of(conf) < best[0]:
                best = (fitness_of(conf), best[1], conf)
            history.append({"eval": evals, "lead": round(conf["lead"], 2),
                            "success": round(100 * conf["success"], 1),
                            "escape_rate": round(100 * conf["escape_rate"], 1),
                            "tokens": tokens_total,
                            "best": round(best[2]["lead"], 2),
                            "phase": "confirm"})
            if ok:
                converged_at = evals
                break
            confirmed_fit = best[0]
        if evals >= EVALS:
            break
        sigma = max(0.05, 0.2 - 0.03 * (evals / pop_size))
        nxt = [best[1]]
        while len(nxt) < pop_size:
            pa = scored[int(rng.integers(pop_size))][1]
            pb = scored[int(rng.integers(pop_size))][1]
            child = np.clip(0.5 * pa + 0.5 * pb + rng.normal(0, sigma, THETA_DIM),
                            0, 1)
            nxt.append(child)
        pop = nxt
    return {"method": "ga", "history": history, "best_theta": best[1],
            "converged_at": converged_at, "tokens_total": tokens_total}


# ======================================================================
# Method 3: Nelder-Mead (classical optimization)
# ======================================================================

def optimize_nelder_mead(seed: int):
    rng = np.random.default_rng(seed + 2)
    x0 = np.clip(np.full(THETA_DIM, 0.5) + rng.normal(0, 0.02, THETA_DIM),
                 0.1, 0.9)
    evals, tokens_total = 0, 0
    best = None  # (fitness, theta, batch)

    def evaluate(x):
        nonlocal evals, tokens_total, best
        x = np.clip(np.asarray(x, float), 0, 1)
        batch = run_batch(x, eval_seed(seed, evals))
        evals += 1
        tokens_total += batch["tokens"]
        f = fitness_of(batch)
        if best is None or f < best[0]:
            best = (f, x.copy(), batch)
        return f

    pts = [x0] + [x0 + 0.12 * np.eye(THETA_DIM)[i] for i in range(THETA_DIM)]
    sim = sorted(((evaluate(p), p) for p in pts), key=lambda t: t[0])
    history, converged_at = [], None
    confirmed_fit = None
    history.append({"eval": evals, "lead": round(best[2]["lead"], 2),
                    "success": round(100 * best[2]["success"], 1),
                    "escape_rate": round(100 * best[2]["escape_rate"], 1),
                    "tokens": tokens_total, "best": round(best[2]["lead"], 2)})
    while evals < EVALS and converged_at is None:
        sim.sort(key=lambda t: t[0])
        f_b, x_b = sim[0]
        x_w = sim[-1][1]
        f_w = sim[-1][0]
        f_s = sim[-2][0]
        centroid = np.mean([x for _, x in sim[:-1]], axis=0)
        xr = centroid + (centroid - x_w)
        fr = evaluate(xr)
        if fr < f_b:
            xe = centroid + 2 * (xr - centroid)
            fe = evaluate(xe)
            sim[-1] = ((fe, xe) if fe < fr else (fr, xr))
        elif fr < f_s:
            sim[-1] = (fr, xr)
        else:
            xc = centroid + (0.5 * (xr - centroid) if fr < f_w
                             else 0.5 * (x_w - centroid))
            fc = evaluate(xc)
            if fc < f_w:
                sim[-1] = (fc, xc)
            elif evals < EVALS - THETA_DIM:
                sim = [sim[0]] + [(evaluate(sim[0][1] + 0.5 * (x - sim[0][1])),
                                   sim[0][1] + 0.5 * (x - sim[0][1]))
                                  for _, x in sim[1:]]
            else:
                sim[-1] = (fc, xc)
        history.append({"eval": evals, "lead": round(best[2]["lead"], 2),
                        "success": round(100 * best[2]["success"], 1),
                        "escape_rate": round(100 * best[2]["escape_rate"], 1),
                        "tokens": tokens_total,
                        "best": round(best[2]["lead"], 2)})
        if meets_floor(best[2]["lead"], best[2]["success"],
                       best[2]["escape_rate"]) \
                and (confirmed_fit is None or best[0] < confirmed_fit):
            ok, conf, evals, tokens_total = confirm(best[1], seed, evals,
                                                    tokens_total)
            if fitness_of(conf) < best[0]:
                best = (fitness_of(conf), best[1], conf)
            history.append({"eval": evals, "lead": round(conf["lead"], 2),
                            "success": round(100 * conf["success"], 1),
                            "escape_rate": round(100 * conf["escape_rate"], 1),
                            "tokens": tokens_total,
                            "best": round(best[2]["lead"], 2),
                            "phase": "confirm"})
            if ok:
                converged_at = evals
    return {"method": "nelder_mead", "history": history,
            "best_theta": best[1], "converged_at": converged_at,
            "tokens_total": tokens_total}


# ======================================================================
# Method 4: behavioral cloning (imitation learning)
# ======================================================================

EXPERT_THETA = np.array([0.5, 1.0, 2.0 / 3.0, 0.5])


def optimize_bc(seed: int, demos: int = 12):
    rng = np.random.default_rng(seed + 3)
    feats, targets = [], []
    history, tokens_total, evals, converged_at = [], 0, 0, None
    for d in range(demos):
        theta = np.clip(EXPERT_THETA + rng.normal(0, 0.06, THETA_DIM), 0, 1)
        brng = np.random.default_rng(eval_seed(seed, evals))
        evals += 1
        releases, outs = [], []
        for _ in range(BATCH):
            prev = outs[-1] if outs else 0
            rel = run_release(knobs(theta), brng)
            outs.append(rel["outcome"])
            releases.append(rel)
            feats.append([1.0] + [1.0 if prev == j else 0.0 for j in range(4)])
            targets.append(theta)
        tokens_total += sum(r["tokens"] for r in releases)
        batch = aggregate(releases)
        history.append({"eval": evals, "lead": round(batch["lead"], 2),
                        "success": round(100 * batch["success"], 1),
                        "escape_rate": round(100 * batch["escape_rate"], 1),
                        "tokens": batch["tokens"], "best": round(batch["lead"], 2),
                        "phase": "demo"})
    feats_a, targets_a = np.array(feats), np.array(targets)
    lam = 1e-3 * np.eye(THETA_DIM + 1)
    w = np.linalg.solve(feats_a.T @ feats_a + lam, feats_a.T @ targets_a)
    for _ in range(2):
        brng = np.random.default_rng(eval_seed(seed, evals))
        evals += 1
        state, releases = 0, []
        for _ in range(BATCH):
            x = np.array([1.0] + [1.0 if state == j else 0.0 for j in range(4)])
            rel = run_release(knobs(np.clip(x @ w, 0, 1)), brng)
            state = rel["outcome"]
            releases.append(rel)
        tokens_total += sum(r["tokens"] for r in releases)
        batch = aggregate(releases)
        history.append({"eval": evals, "lead": round(batch["lead"], 2),
                        "success": round(100 * batch["success"], 1),
                        "escape_rate": round(100 * batch["escape_rate"], 1),
                        "tokens": batch["tokens"], "best": round(batch["lead"], 2),
                        "phase": "verify"})
        if meets_floor(batch["lead"], batch["success"], batch["escape_rate"]) \
                and converged_at is None:
            converged_at = evals
    theta_final = np.clip(np.array([1.0, 1.0, 0, 0, 0.0]) @ w, 0, 1)
    return {"method": "bc", "history": history, "best_theta": theta_final,
            "converged_at": converged_at, "tokens_total": tokens_total,
            "weights": w.tolist()}


# ======================================================================
# Method 5: evolution strategies (OpenAI-ES, gradient-free alignment)
# ======================================================================

def optimize_es(seed: int, pairs: int = 3, sigma: float = 0.15, alpha: float = 0.2):
    rng = np.random.default_rng(seed + 4)
    mean = np.full(THETA_DIM, 0.5)
    history, best, converged_at = [], None, None
    evals, tokens_total, confirmed_fit = 0, 0, None
    while evals < EVALS and converged_at is None:
        samples = []
        for _ in range(pairs):
            eps = rng.normal(0, 1, THETA_DIM)
            for sign in (1.0, -1.0):
                theta = np.clip(mean + sign * sigma * eps, 0, 1)
                batch = run_batch(theta, eval_seed(seed, evals))
                evals += 1
                tokens_total += batch["tokens"]
                samples.append((fitness_of(batch), eps, sign, batch, theta))
        order = np.argsort([s[0] for s in samples])
        ranks = np.argsort(order)
        u = np.log(len(ranks) + 1) - np.log(ranks + 1)
        u /= u.sum()
        grad = sum(ui * s[2] * s[1] for ui, s in zip(u, samples))
        mean = np.clip(mean + alpha * grad, 0, 1)
        bb = min(samples, key=lambda s: s[0])
        if best is None or bb[0] < best[0]:
            best = bb
        history.append({"eval": evals, "lead": round(best[3]["lead"], 2),
                        "success": round(100 * best[3]["success"], 1),
                        "escape_rate": round(100 * best[3]["escape_rate"], 1),
                        "tokens": tokens_total, "best": round(best[3]["lead"], 2)})
        if meets_floor(best[3]["lead"], best[3]["success"],
                       best[3]["escape_rate"]) \
                and (confirmed_fit is None or best[0] < confirmed_fit):
            ok, conf, evals, tokens_total = confirm(best[4], seed, evals,
                                                    tokens_total)
            if fitness_of(conf) < best[0]:
                best = (fitness_of(conf), best[1], best[2], conf, best[4])
            history.append({"eval": evals, "lead": round(conf["lead"], 2),
                            "success": round(100 * conf["success"], 1),
                            "escape_rate": round(100 * conf["escape_rate"], 1),
                            "tokens": tokens_total,
                            "best": round(best[3]["lead"], 2),
                            "phase": "confirm"})
            if ok:
                converged_at = evals
    return {"method": "es", "history": history, "best_theta": best[4],
            "converged_at": converged_at, "tokens_total": tokens_total}


# ======================================================================
# Orchestration
# ======================================================================

METHODS = {
    "rl_q": optimize_qlearning,
    "ga": optimize_ga,
    "nelder_mead": optimize_nelder_mead,
    "bc": optimize_bc,
    "es": optimize_es,
}
COMPETITORS = ["ga", "nelder_mead", "bc", "es"]
METHOD_LABELS = {
    "default": "default pipeline (no tuning)",
    "rl_q": "RL: tabular Q-learning",
    "ga": "evolutionary algorithm",
    "nelder_mead": "Nelder-Mead (classical)",
    "bc": "behavioral cloning (imitation)",
    "es": "evolution strategies (OpenAI-ES)",
}


def final_metrics(theta) -> dict:
    leads, succ, esc, toks = [], [], [], 0
    for v in range(VERIFY_EVALS):
        batch = run_batch(theta, VERIFY_SEED + v)
        leads.append(batch["lead"])
        succ.append(batch["success"])
        esc.append(batch["escape_rate"])
        toks += batch["tokens"]
    return {"lead": round(float(np.mean(leads)), 2),
            "success": round(100 * float(np.mean(succ)), 1),
            "escape_rate": round(100 * float(np.mean(esc)), 1),
            "tokens": toks}


def main():
    results = {}
    results["default"] = {"knobs": describe(knobs(DEFAULT_THETA)),
                          "final": final_metrics(DEFAULT_THETA)}
    print(f"default pipeline: {results['default']['knobs']} -> "
          f"{results['default']['final']}")
    for name, fn in METHODS.items():
        runs = []
        for seed in SEEDS:
            out = fn(seed)
            out["final"] = final_metrics(out["best_theta"])
            out["knobs"] = describe(knobs(out["best_theta"]))
            out.pop("weights", None)
            runs.append(out)
            print(f"{name} seed={seed}: {out['knobs']}; "
                  f"converged_at={out['converged_at']}; "
                  f"tokens={out['tokens_total']}; final={out['final']}")
        results[name] = {"runs": runs, "label": METHOD_LABELS[name]}

    summary = {"default": {"final_lead": results["default"]["final"]["lead"],
                           "final_success": results["default"]["final"]["success"],
                           "final_escape": results["default"]["final"]["escape_rate"],
                           "tokens_total": 0, "converged_at": None}}
    for name in METHODS:
        runs = results[name]["runs"]
        conv = [r["converged_at"] for r in runs if r["converged_at"]]
        summary[name] = {
            "final_lead": round(float(np.mean([r["final"]["lead"] for r in runs])), 2),
            "final_lead_sd": round(float(np.std([r["final"]["lead"] for r in runs])), 2),
            "final_success": round(float(np.mean([r["final"]["success"] for r in runs])), 1),
            "final_escape": round(float(np.mean([r["final"]["escape_rate"] for r in runs])), 1),
            "tokens_total": int(round(float(np.mean([r["tokens_total"] for r in runs])))),
            "tokens_total_sd": int(round(float(np.std([r["tokens_total"] for r in runs])))),
            "converged_at": (round(float(np.mean(conv)), 1) if conv else None),
            "converged_runs": len(conv)}
    results["summary"] = summary
    for name in COMPETITORS:
        summary[name]["verified"] = (summary[name]["converged_at"] is not None
                                     and summary[name]["final_lead"] <= LEAD_FLOOR
                                     and summary[name]["final_success"] >= 100 * SUCCESS_FLOOR)
    verified = [n for n in COMPETITORS if summary[n]["verified"]]
    competitor_best = min(verified or COMPETITORS,
                          key=lambda n: summary[n]["tokens_total"])
    results["winner_competitor"] = competitor_best
    print("summary: " + json.dumps(summary, indent=2))
    print(f"WINNER among RL competitors: {competitor_best}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "exp12_delivery.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str),
                   encoding="utf-8")
    print(f"[OK] {out}")
    make_figures(results)


def make_figures(results: dict):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    colors = {"rl_q": C_BLUE, "ga": C_GREEN, "nelder_mead": C_GRAY,
              "bc": C_ORANGE, "es": C_PURPLE}

    def padded(runs, key):
        max_len = max(len(r["history"]) for r in runs)
        curves = []
        for r in runs:
            ys = [h[key] for h in r["history"]]
            ys += [ys[-1]] * (max_len - len(ys))
            curves.append(ys)
        return np.arange(1, max_len + 1), np.mean(curves, axis=0)

    # ---- fig22: convergence of lead time --------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for name in METHODS:
        xs, ys = padded(results[name]["runs"], "lead")
        ax.plot(xs, ys, "o-", ms=3.5, lw=1.8, color=colors[name],
                label=METHOD_LABELS[name])
    ax.axhline(results["default"]["final"]["lead"], color=C_RED, ls="--", lw=1.4,
               label="default pipeline (no tuning)")
    ax.axhline(LEAD_FLOOR, color=C_GREEN, ls=":", lw=1.4,
               label=f"lead-time floor {LEAD_FLOOR:.0f} min")
    ax.set_xlabel("alignment evaluation (release batch of 10)")
    ax.set_ylabel("mean lead time, min")
    ax.set_title("Delivery pipeline tuning: lead time versus alignment budget")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig22_delivery_convergence.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig23: tokens ----------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name in METHODS:
        runs = results[name]["runs"]
        max_len = max(len(r["history"]) for r in runs)
        curves = []
        for r in runs:
            ts = np.cumsum([h["tokens"] for h in r["history"]]) / 1000.0
            ts = np.append(ts, [ts[-1]] * (max_len - len(ts)))
            curves.append(ts[:max_len])
        xs = np.arange(1, max_len + 1)
        ax1.plot(xs, np.mean(curves, axis=0), "o-", ms=3.5, lw=1.8,
                 color=colors[name], label=METHOD_LABELS[name])
    ax1.set_xlabel("alignment evaluation")
    ax1.set_ylabel("cumulative tokens, thousand")
    ax1.set_title("(a) Token cost of alignment")
    ax1.legend(frameon=False, fontsize=8)
    ax1.spines[["top", "right"]].set_visible(False)

    names = list(METHODS)
    toks = [results["summary"][n]["tokens_total"] / 1000.0 for n in names]
    sd = [results["summary"][n]["tokens_total_sd"] / 1000.0 for n in names]
    ax2.barh(range(len(names)), toks, xerr=sd, color=[colors[n] for n in names])
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels([METHOD_LABELS[n] for n in names], fontsize=8.5)
    ax2.invert_yaxis()
    for i, v in enumerate(toks):
        ax2.text(v + 5, i, f"{v:.0f}k", va="center", fontsize=8, color="#444444")
    ax2.set_xlabel("total alignment tokens, thousand (mean over seeds)")
    ax2.set_title("(b) Total tokens until convergence")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Token consumption of delivery-policy alignment",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig23_delivery_tokens.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig24: final quality --------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    names = ["default"] + list(METHODS)
    panels = [("final_lead", "mean lead time, min"),
              ("final_success", "delivered releases, %"),
              ("final_escape", "escaped regressions, %")]
    for ax, (key, ylabel) in zip(axes, panels):
        vals = [results["summary"][n][key] for n in names]
        cols = [C_RED if n == "default" else colors[n] for n in names]
        ax.bar(range(len(names)), vals, color=cols)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([METHOD_LABELS[n] for n in names], fontsize=7,
                           rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Final pipeline quality after tuning (fresh verification batches)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig24_delivery_final.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
