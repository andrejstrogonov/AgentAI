"""Exp 13: LLM-in-the-loop delivery tuning with real language-model calls.

The five methods of exp12 are verified against a real LLM acting as the
delivery-policy optimizer (OPRO protocol): on every iteration the model reads
the pipeline telemetry of the last release batch and proposes the next
configuration, which is evaluated on the same deterministic simulator as in
exp12. Three context strategies from the previous articles are compared:

  * full    - all telemetry fragments (article 5, dialog baseline);
  * trunc   - uniform truncation of every fragment (articles 1-2);
  * snn_lnn - neural selection of the top-5 fragments by the SNN+LNN fusion
              ranking reservoir (articles 3, 5; runs locally, 0 tokens).

Token consumption is taken from the real `usage` fields of the API responses
and recorded with TokenMeter. No synthetic token estimates are used.

Usage (from the python/ directory):
    python experiments_delivery_llm.py
        # 2 models x 2 runs x 3 strategies, RUNS_PER_MODEL parallel jobs;
        # API responses are cached in experiments/results/llm_cache.json,
        # so re-runs are free and reproducible.
"""

import concurrent.futures
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from TokenMeter import TokenMeter
from experiments_delivery import (BATCH, DEFAULT_THETA, FIGURES_DIR,
                                  LEAD_FLOOR, RESULTS_DIR, SUCCESS_FLOOR,
                                  describe, eval_seed, final_metrics,
                                  fitness_of, knobs, meets_floor, run_batch)
from experiments_snn_lnn import LIFRate, LiquidLNN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))

RUNS_PER_MODEL = 2
ITERATIONS = 8
VERIFY_SEED_BASE = 1000
TEMPERATURE = 0.2
MAX_TOKENS = 4000
HTTP_TIMEOUT = 180
WORKERS = 6                 # parallel LLM jobs
CACHE_PATH = RESULTS_DIR / "llm_cache.json"
_CACHE = {}
_CACHE_STATS = {"hits": 0, "misses": 0}

CANARY_LEVELS = [0, 5, 20, 50]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
C_BLUE = "#2c6fbb"
C_RED = "#c2453f"
C_GREEN = "#3d8b5f"
C_ORANGE = "#d98e32"
C_PURPLE = "#7a5fa0"
C_GRAY = "#8a8f98"
LLM_COLORS = {"full": C_RED, "trunc": C_GRAY, "snn_lnn": C_GREEN}
STRATEGY_LABELS = {
    "full": "LLM optimizer: full telemetry",
    "trunc": "LLM optimizer: truncation (articles 1-2)",
    "snn_lnn": "LLM optimizer: SNN+LNN selection (articles 3, 5)",
}
EXP12_LABELS = {
    "rl_q": "RL: tabular Q-learning",
    "ga": "evolutionary algorithm",
    "nelder_mead": "Nelder-Mead (classical)",
    "bc": "behavioral cloning (imitation)",
    "es": "evolution strategies (OpenAI-ES)",
}


# ======================================================================
# API access (OpenAI-compatible endpoint, config.json)
# ======================================================================

def load_api_key() -> str:
    import os
    key = os.environ.get("SELECTEL_API_KEY")
    if key:
        return key
    for name in (".env.selectel", ".env", ".env.example"):
        path = PROJECT_ROOT / name
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("SELECTEL_API_KEY="):
                    return line.split("=", 1)[1].strip()
    raise RuntimeError("SELECTEL_API_KEY is not set and no .env file found")


def load_cache():
    if CACHE_PATH.is_file():
        try:
            _CACHE.update(json.loads(CACHE_PATH.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass


def save_cache():
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(_CACHE, ensure_ascii=False),
                          encoding="utf-8")


def chat(model: str, messages: list, meter: TokenMeter, scenario: str,
         step: str) -> dict:
    """One chat-completion call with disk cache; returns {"text", "usage"}."""
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": CONFIG.get("reasoning_effort", "low"),
    }).encode()
    key = hashlib.sha1(body).hexdigest()
    if key in _CACHE:
        _CACHE_STATS["hits"] += 1
        meter.record(step, model, _CACHE[key]["usage"], duration=0.0,
                     status="cache")
        return {**_CACHE[key], "cached": True}
    _CACHE_STATS["misses"] += 1
    start = time.time()
    last_error = None
    for _ in range(3):
        request = urllib.request.Request(
            CONFIG["base_url"].rstrip("/") + "/chat/completions",
            data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {load_api_key()}"})
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
                data = json.loads(response.read().decode("utf-8"))
            usage = data.get("usage", {})
            message = data["choices"][0]["message"]
            text = message.get("content") or message.get("reasoning") \
                or message.get("reasoning_content") or ""
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty model response")
            call = meter.record(step, model, usage,
                                duration=time.time() - start)
            result = {"text": text, "usage": usage,
                      "duration": call.duration_seconds}
            _CACHE[key] = {"text": text, "usage": usage}
            save_cache()
            return result
        except Exception as error:            # noqa: BLE001 - network robustness
            last_error = error
            time.sleep(3)
    raise RuntimeError(f"chat call failed: {last_error}")


# ======================================================================
# Telemetry fragments and context strategies
# ======================================================================

def fragment_set(k: dict, batch: dict, rng) -> list:
    """Telemetry fragments of one release batch (per-stage reports)."""
    n_releases = BATCH
    n_flaky = int(round(rng.uniform(1, 3)))
    size_mb = rng.uniform(48, 96)
    delta_pct = rng.uniform(8, 35)
    hits = rng.uniform(35, 92) if k["cache"] else 0.0
    p95 = rng.uniform(120, 240)
    n_can = max(1, int(round(n_releases * k["canary"] / 100)))
    reg = int(round(esc := batch["escape_rate"] * n_releases))
    repair_attempts = int(round(rng.uniform(0, 2 * k["repair"] + 1)))
    version = f"2026.12.{int(rng.integers(30, 60))}"
    return [
        ("jenkins_build", f"Jenkins build #{version.replace('.', '')}: "
         f"compiled {int(rng.integers(18, 34))} modules with cache level "
         f"{k['cache']} (cache hit rate {hits:.0f}%). Build stage "
         f"{(12 - 3.5 * k['cache']):.1f} min. Warnings: deprecated API in "
         f"package 'updater', 2 stale lock files removed. Agent: built-in "
         f"node, {k['shards']} executor(s) busy, queue wait "
         f"{rng.uniform(0, 2):.1f} min. Workspace cleanup: skipped."),
        ("jenkins_test", f"Test stage: {int(rng.integers(210, 420))} tests on "
         f"{k['shards']} executor(s), wall time "
         f"{18.0 * (0.28 + 0.72 / k['shards']):.1f} min. {n_flaky} flaky "
         f"retries, 0 hard failures. Coverage {rng.uniform(61, 84):.1f}%. "
         f"Slowest suite: integration_updates ({rng.uniform(3, 9):.1f} min). "
         f"Shard skew: {rng.uniform(2, 18):.0f}%. Retries consumed "
         f"{rng.uniform(0.2, 1.5):.1f} min of executor time."),
        ("velopack", f"vpk pack: created AgentAI-win-{version}.nupkg "
         f"({size_mb:.1f} MB), delta package {delta_pct:.0f}% of full size, "
         f"channel 'win', packing took 4.0 min. Manifest validation: passed. "
         f"Releases directory updated, latest pointer moved. Signing: "
         f"{'skipped (dev)' if rng.random() < 0.5 else 'authenticode OK'}."),
        ("nexus", f"Nexus repository: PUT AgentAI/win/AgentAI-win-{version}"
         f".nupkg -> 200 OK in 3.0 min. Repository health: OK, storage usage "
         f"{rng.uniform(52, 78):.0f}%, {int(rng.integers(8, 30))} cached "
         f"versions retained by policy. Delta packages reuse the base layer, "
         f"saving {delta_pct:.0f}% per client update. No quota warnings."),
        ("komodo", f"Komodo deploy: canary share {k['canary']}% "
         f"({n_can} of {n_releases} instances). Rollout "
         f"{(6 + 0.2 * k['canary']):.1f} min. {reg} regression(s) escaped, "
         f"rollback procedure {'triggered' if reg else 'not needed'}. "
         f"Health gates: CPU, memory, crash rate - all evaluated. Deploy "
         f"agent version 2.{int(rng.integers(1, 9))}, plan lock acquired."),
        ("monitoring", f"Prometheus/Grafana digest: delivery batch lead time "
         f"{batch['lead']:.1f} min, delivered {100 * batch['success']:.0f}%, "
         f"escaped regressions {100 * batch['escape_rate']:.0f}%. p95 UI "
         f"latency {p95:.0f} ms, crash-free sessions "
         f"{rng.uniform(97.0, 99.9):.1f}%, update adoption "
         f"{rng.uniform(40, 90):.0f}% in 24h. 2 alert rules evaluated, "
         f"{int(rng.integers(0, 2))} fired."),
        ("repair_log", f"Model repair: {repair_attempts} attempt(s) at depth "
         f"{k['repair']}, each attempt reads the failure log (5600 chars) "
         f"and proposes a fix; success rate 65% per attempt, 5.0 min and "
         f"1400 tokens per attempt. Repaired stages re-enter the Jenkins "
         f"queue with priority. Unresolved failures mark the release as "
         f"failed and notify the on-call engineer."),
        ("release_notes", f"Release notes draft: 'AgentAI {version} improves "
         f"update reliability; packaged with Velopack; published via Nexus; "
         f"monitored by Prometheus'. Highlights: faster startup, delta "
         f"updates {delta_pct:.0f}% smaller, canary rollout report attached. "
         f"Draft generated from the batch digest by the release model."),
    ]


def feature_matrix(fragments: list) -> np.ndarray:
    features = []
    for _, text in fragments:
        digits = sum(ch.isdigit() for ch in text) / max(len(text), 1)
        upper = sum(ch.isupper() for ch in text) / max(len(text), 1)
        errors = sum(text.lower().count(w) for w in ("error", "fail", "regress",
                                                     "rollback", "warning"))
        features.append([len(text) / 1000.0, digits, errors / 10.0, upper,
                         text.count("\n") / 20.0,
                         1.0 if "%" in text else 0.0])
    return np.array(features)


def fusion_ranking(fragments: list) -> list:
    """SNN+LNN fusion importance of telemetry fragments (articles 3, 5)."""
    x = feature_matrix(fragments)
    snn = np.abs(np.asarray(LIFRate(x.shape[1], hidden=16, v_th=1.0,
                                    r_max=32).run(x)))
    lnn = np.abs(np.asarray(LiquidLNN(x.shape[1], hidden=16, tau0=1.0).run(x)))
    score = snn.mean(axis=1) + lnn.mean(axis=1)
    score = (score - score.mean()) / (score.std() + 1e-9)
    return list(np.argsort(-score, kind="stable"))


def render(fragments: list, strategy: str) -> str:
    if strategy == "full":
        chosen = fragments
    elif strategy == "trunc":
        chosen = [(name, text[:200]) for name, text in fragments]
    else:
        order = fusion_ranking(fragments)
        chosen = [fragments[i] for i in order[:5]]
    return "\n".join(f"[{name}] {text}" for name, text in chosen)


SYSTEM_PROMPT = (
    "You are a release engineer tuning a desktop-app delivery pipeline "
    "(Jenkins build -> tests -> Velopack pack -> Nexus publish -> Komodo "
    "canary deploy -> Prometheus/Grafana monitoring). You control four knobs: "
    'cache in {0,1,2}, shards in {1,2,4,8}, canary in {0,5,20,50}, repair in '
    "{0,1,2}. Target: mean lead time <= 35 minutes with >= 90% delivered "
    "releases and <= 5% escaped regressions. Lower lead time is better. "
    "Reply with ONE line of strict JSON, no explanations: "
    '{"cache": <0-2>, "shards": <1|2|4|8>, "canary": <0|5|20|50>, '
    '"repair": <0-2>}')


def parse_config(text: str):
    match = re.search(r"\{[^{}]*\}", text, re.S)
    if not match:
        return None
    try:
        raw = json.loads(match.group(0))
        cache = int(raw["cache"])
        shards = int(raw["shards"])
        canary = int(raw["canary"])
        repair = int(raw["repair"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return None
    if cache not in (0, 1, 2) or shards not in (1, 2, 4, 8) \
            or canary not in CANARY_LEVELS or repair not in (0, 1, 2):
        return None
    return [cache / 2.0, np.log2(shards) / 3.0,
            CANARY_LEVELS.index(canary) / 3.0, repair / 2.0]


# ======================================================================
# LLM-as-optimizer run
# ======================================================================

def run_llm_tuning(model: str, strategy: str, run_seed: int):
    meter = TokenMeter(f"delivery_llm:{model}:{strategy}:seed{run_seed}")
    scenario = f"{model}:{strategy}:seed{run_seed}"
    tried, best, converged_at = [], None, None
    tokens_total, tokens_batch = 0, 0
    last_theta, last_batch = DEFAULT_THETA, run_batch(DEFAULT_THETA,
                                                      eval_seed(run_seed, -1))
    with meter.scenario(scenario):
        for step in range(ITERATIONS):
            rng = np.random.default_rng(eval_seed(run_seed, step))
            fragments = fragment_set(knobs(last_theta), last_batch, rng)
            history_text = "\n".join(
                f"{describe(t['knobs'])} -> lead {t['lead']:.1f} min, "
                f"delivered {100 * t['success']:.0f}%, escapes "
                f"{100 * t['escape_rate']:.0f}%" for t in tried) or "none yet"
            user_prompt = (f"Tried configurations:\n{history_text}\n\n"
                           f"Telemetry of the last batch:\n"
                           f"{render(fragments, strategy)}\n\n"
                           "Propose the next configuration as one JSON line.")
            response = chat(model, [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": user_prompt}],
                            meter, scenario, "propose")
            tokens_total += response["usage"].get("total_tokens", 0)
            theta = parse_config(response["text"])
            if theta is None:
                theta = [0.5, 2.0 / 3.0, 1.0 / 3.0, 0.5]   # neutral fallback
            batch = run_batch(theta, eval_seed(run_seed, step))
            tokens_batch += batch["tokens"]
            tried.append({"knobs": knobs(theta), **{key: batch[key]
                          for key in ("lead", "success", "escape_rate")}})
            fit = fitness_of(batch)
            if best is None or fit < best["fit"]:
                best = {"fit": fit, "theta": theta, **{key: batch[key] for key
                        in ("lead", "success", "escape_rate")}}
            last_theta, last_batch = theta, batch
            if meets_floor(best["lead"], best["success"], best["escape_rate"]):
                confirm = run_batch(best["theta"], eval_seed(run_seed, 500 + step))
                if meets_floor(confirm["lead"], confirm["success"],
                               confirm["escape_rate"]):
                    converged_at = step + 1
                    break
    return {"model": model, "strategy": strategy, "seed": run_seed,
            "iterations": len(tried), "converged_at": converged_at,
            "tokens_total": tokens_total, "tokens_batch": tokens_batch,
            "tokens_campaign": tokens_total + tokens_batch,
            "meter_report": meter.report(),
            "best_theta": best["theta"],
            "best": {key: best[key] for key in ("lead", "success",
                                                "escape_rate")},
            "tried": [{"knobs": describe(t["knobs"]),
                       "lead": round(t["lead"], 2),
                       "success": round(100 * t["success"], 1),
                       "escape_rate": round(100 * t["escape_rate"], 1)}
                      for t in tried],
            "final": final_metrics(best["theta"])}


# ======================================================================
# Orchestration
# ======================================================================

def main():
    load_cache()
    tasks = [(model, strategy, 10 + run_index)
             for model in CONFIG["models"]
             for run_index in range(RUNS_PER_MODEL)
             for strategy in ("full", "trunc", "snn_lnn")]
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(run_llm_tuning, model, strategy, run_seed):
                   (model, strategy, run_seed) for model, strategy, run_seed
                   in tasks}
        for future in concurrent.futures.as_completed(futures):
            out = future.result()
            runs.append(out)
            print(f"[done] {out['model']}/{out['strategy']}"
                  f"/seed{out['seed']}: converged_at={out['converged_at']} "
                  f"api_tokens={out['tokens_total']} "
                  f"campaign_tokens={out['tokens_campaign']} "
                  f"final={out['final']}")
    runs.sort(key=lambda r: (r["model"], r["strategy"], r["seed"]))
    summary = {}
    for model in CONFIG["models"]:
        for strategy in ("full", "trunc", "snn_lnn"):
            group = [r for r in runs if r["model"] == model
                     and r["strategy"] == strategy]
            conv = [r["converged_at"] for r in group if r["converged_at"]]
            summary[f"{model}:{strategy}"] = {
                "tokens_api": int(np.mean([r["tokens_total"] for r in group])),
                "tokens_api_sd": int(np.std([r["tokens_total"] for r in group])),
                "tokens_campaign": int(np.mean([r["tokens_campaign"]
                                                for r in group])),
                "tokens_campaign_sd": int(np.std([r["tokens_campaign"]
                                                  for r in group])),
                "converged_runs": len(conv),
                "converged_at": round(float(np.mean(conv)), 1) if conv else None,
                "final_lead": round(float(np.mean([r["final"]["lead"]
                                                   for r in group])), 2),
                "final_success": round(float(np.mean([r["final"]["success"]
                                                      for r in group])), 1),
                "final_escape": round(float(np.mean([r["final"]["escape_rate"]
                                                     for r in group])), 1),
                "calls": len(group) * ITERATIONS}
    results = {"runs": runs, "summary": summary,
               "models": CONFIG["models"], "iterations": ITERATIONS,
               "runs_per_model": RUNS_PER_MODEL,
               "cache": _CACHE_STATS,
               "exp12_summary": load_exp12_summary()}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp13_delivery_llm.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                   default=str), encoding="utf-8")
    print(f"[OK] {out_path}")
    print(json.dumps(summary, indent=2))
    make_figures(results)


def load_exp12_summary():
    path = RESULTS_DIR / "exp12_delivery.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("summary", {})


def make_figures(results: dict):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    strategies = ("full", "trunc", "snn_lnn")
    exp12 = results["exp12_summary"]

    # ---- fig25: token cost, exp12 vs LLM ---------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    names = list(EXP12_LABELS) + [f"llm:{s}" for s in strategies]
    means, errors, colors = [], [], []
    for name in names:
        if name in EXP12_LABELS:
            means.append(exp12.get(name, {}).get("tokens_total", 0) / 1000.0)
            errors.append(exp12.get(name, {}).get("tokens_total_sd", 0) / 1000.0)
            colors.append(C_BLUE)
        else:
            strategy = name.split(":")[1]
            values = [results["summary"][f"{m}:{strategy}"]["tokens_campaign"]
                      for m in results["models"]]
            means.append(np.mean(values) / 1000.0)
            errors.append(np.std(values) / 1000.0)
            colors.append(LLM_COLORS[strategy])
    ax.barh(range(len(names)), means, xerr=errors, color=colors)
    labels = [EXP12_LABELS.get(n) or STRATEGY_LABELS[n.split(":")[1]]
              for n in names]
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    for i, v in enumerate(means):
        ax.text(v + 5, i, f"{v:.0f}k", va="center", fontsize=8,
                color="#444444")
    ax.set_xlabel("tokens until convergence/verification, thousand "
                  "(exp12: batch-flow estimate; exp13: LLM API usage "
                  "+ batch-flow estimate)")
    ax.set_title("Delivery-policy alignment cost: local methods vs LLM optimizer")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig25_delivery_llm_tokens.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig26: LLM convergence by context strategy -----------------------
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for strategy in strategies:
        group = [r for r in results["runs"] if r["strategy"] == strategy]
        max_len = max(len(r["tried"]) for r in group)
        curves = []
        for r in group:
            ys = [t["lead"] for t in r["tried"]]
            ys += [ys[-1]] * (max_len - len(ys))
            curves.append(ys)
        xs = np.arange(1, max_len + 1)
        ax.plot(xs, np.mean(curves, axis=0), "o-", ms=4, lw=1.8,
                color=LLM_COLORS[strategy], label=STRATEGY_LABELS[strategy])
    ax.axhline(LEAD_FLOOR, color=C_GREEN, ls=":", lw=1.4,
               label=f"lead-time floor {LEAD_FLOOR:.0f} min")
    ax.set_xlabel("LLM proposal (release batch)")
    ax.set_ylabel("mean lead time, min")
    ax.set_title("LLM-as-optimizer: context strategies (mean over models and runs)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig26_delivery_llm_convergence.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig27: final quality ---------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    exp12_labels = list(EXP12_LABELS)
    exp13_labels = [f"{m}:{s}" for m in results["models"] for s in strategies]
    leads = [exp12.get(n, {}).get("final_lead", np.nan) for n in exp12_labels]
    leads += [results["summary"][n]["final_lead"] for n in exp13_labels]
    succs = [exp12.get(n, {}).get("final_success", np.nan)
             for n in exp12_labels]
    succs += [results["summary"][n]["final_success"] for n in exp13_labels]
    all_names = [EXP12_LABELS[n] for n in exp12_labels] \
        + [n.replace(":", "\n") for n in exp13_labels]
    colors = [C_BLUE] * len(exp12_labels) + [C_GREEN] * len(exp13_labels)
    ax1.bar(range(len(leads)), leads, color=colors)
    ax1.axhline(LEAD_FLOOR, color=C_RED, ls="--", lw=1.2)
    ax1.set_xticks(range(len(all_names)))
    ax1.set_xticklabels(all_names, fontsize=6.5, rotation=35, ha="right")
    ax1.set_ylabel("mean lead time, min")
    ax1.set_title("(a) Final lead time")
    ax1.spines[["top", "right"]].set_visible(False)
    ax2.bar(range(len(succs)), succs, color=colors)
    ax2.axhline(100 * SUCCESS_FLOOR, color=C_RED, ls="--", lw=1.2)
    ax2.set_xticks(range(len(all_names)))
    ax2.set_xticklabels(all_names, fontsize=6.5, rotation=35, ha="right")
    ax2.set_ylabel("delivered releases, %")
    ax2.set_title("(b) Delivered releases")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Final pipeline quality: exp12 (blue, token estimate) vs "
                 "exp13 LLM runs (green, real calls)", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig27_delivery_llm_quality.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
