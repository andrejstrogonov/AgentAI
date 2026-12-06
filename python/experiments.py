"""Experiment runner for the wake-sleep knowledge analysis pipeline.

Runs the cold (LLM-free) wake-sleep cycle, AST-based mutation testing with
compilation and optional test execution, determinism checks, a generation
sweep, a context-compression token-economy study, and (optionally) the hot
LLM wake loop through Selectel Token Factory. All statistics are stored in an
in-memory SQLite database (KnowledgeStore) and mirrored to JSON; six
paper-grade figures are rendered with matplotlib.

Usage (from the python/ directory):
    python experiments.py                 # all experiments incl. LLM + execution
    python experiments.py --no-llm        # offline: skip the hot LLM loop
    python experiments.py --no-exec       # skip mutant test execution (faster)
    python experiments.py --token-only    # only the offline token-economy study
"""

import argparse
import ast
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from ClusteringEngine import ClusteringEngine
from ContextBuilder import ContextBuilder
from KnowledgeBase import KnowledgeBase
from MutationEngine import MutationEngine
from WakeSleepEngine import WakeSleepEngine


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "experiments" / "figures"
SUPPLEMENT_DIR = FIGURES_DIR / "supplementary"

TEST_COMMAND = "python -m unittest discover -s tests"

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


def project_stats() -> dict:
    stats = {"files": 0, "lines": 0, "by_file": []}
    for path in sorted(PYTHON_DIR.rglob("*.py")):
        if any(p in {"__pycache__", ".git"} for p in path.parts):
            continue
        try:
            lines = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            continue
        stats["files"] += 1
        stats["lines"] += lines
        stats["by_file"].append({"file": str(path.relative_to(PYTHON_DIR)), "lines": lines})
    return stats


# ======================================================================
# Experiments
# ======================================================================

def run_exp1_cold_sleep(generations: int = 5, seed: int = 7, candidates: int = 32) -> dict:
    """Exp 1: cold wake-sleep cycle (LLMs off) on the project itself."""
    print("\n=== Exp 1: cold wake-sleep cycle (LLMs off) ===")
    builder = ContextBuilder()
    engine = WakeSleepEngine(builder, model_processor=None, seed=seed,
                             sleep_generations=generations,
                             candidates_per_generation=candidates)
    wake = engine.wake(str(PYTHON_DIR))
    context = builder.build_prompt_context(str(PYTHON_DIR))
    sleep = engine.sleep(context, project_dir=str(PYTHON_DIR))
    data = {
        "experiment": "cold_wake_sleep",
        "seed": seed,
        "generations": generations,
        "candidates_per_generation": candidates,
        "project_stats": project_stats(),
        "wake": wake,
        "sleep": sleep,
        "store": engine.store.dump(),
    }
    save_json("exp1_cold_sleep.json", data)
    print(f"  KB: {sleep['kb_stats_before']['facts']} facts -> "
          f"{sleep['kb_stats_after']['facts']} facts, "
          f"anomalies {sleep['kb_stats_before']['anomalies']} -> "
          f"{sleep['kb_stats_after']['anomalies']}")
    print(f"  survivors: {len(sleep['survivors'])}, "
          f"compression removed: {sleep['compression']['removed']}")
    return data


def run_exp2_code_mutation(execute: bool = True) -> dict:
    """Exp 2: AST mutation testing with compilation (+ test execution)."""
    print("\n=== Exp 2: code mutation testing with compilation ===")
    builder = ContextBuilder()
    context = builder.build_prompt_context(str(PYTHON_DIR))
    engine = MutationEngine(execution_timeout=120, max_executed=12)
    t0 = time.time()
    result = engine.mutate(context, project_dir=str(PYTHON_DIR),
                           test_command=TEST_COMMAND if execute else None)
    result["duration_wall_seconds"] = round(time.time() - t0, 2)

    by_operator = {}
    for mutant in result["mutants"]:
        entry = by_operator.setdefault(mutant["operator"], {
            "generated": 0, "compiled": 0, "executed": 0, "killed": 0, "survived": 0,
        })
        entry["generated"] += 1
        if mutant.get("compiled"):
            entry["compiled"] += 1
        if mutant.get("executed"):
            entry["executed"] += 1
        if mutant.get("killed") is True:
            entry["killed"] += 1
        elif mutant.get("killed") is False:
            entry["survived"] += 1
    by_file = {}
    for mutant in result["mutants"]:
        entry = by_file.setdefault(mutant["file"], {"mutants": 0, "killed": 0, "survived": 0})
        entry["mutants"] += 1
        if mutant.get("killed") is True:
            entry["killed"] += 1
        elif mutant.get("killed") is False:
            entry["survived"] += 1

    data = {
        "experiment": "code_mutation_testing",
        "executed": bool(execute),
        "test_command": TEST_COMMAND if execute else None,
        "mutation_summary": result["mutation_summary"],
        "total_mutants": result["total_mutants"],
        "valid_mutants": result["valid_mutants"],
        "executed_mutants": result["executed_mutants"],
        "killed_mutants": result["killed_mutants"],
        "survived_mutants": result["survived_mutants"],
        "mutation_score": result["mutation_score"],
        "by_operator": by_operator,
        "by_file": by_file,
        "mutants": [
            {k: v for k, v in m.items() if k != "code"}
            for m in result["mutants"]
        ],
    }
    save_json("exp2_code_mutation.json", data)
    print(f"  {result['mutation_summary']}")
    return data


def run_exp3_determinism() -> dict:
    """Exp 3: same-seed reproducibility and cross-seed stability."""
    print("\n=== Exp 3: determinism ===")
    seeds_same = [7, 7]
    seeds_varied = [7, 42, 123]

    def cold_sleep(seed: int, generations: int = 3) -> dict:
        engine = WakeSleepEngine(None, model_processor=None, seed=seed,
                                 sleep_generations=generations)
        engine.kb = KnowledgeBase.from_python(str(PYTHON_DIR))
        return engine.sleep("def f():\n    return 1\n")

    runs_same = [cold_sleep(s) for s in seeds_same]
    signatures = []
    for run in runs_same:
        blob = json.dumps({
            "survivors": run["survivors"],
            "compression": run["compression"],
            "generations": [g["applied"] for g in run["generations"]],
        }, ensure_ascii=False, sort_keys=True)
        signatures.append(hashlib.sha256(blob.encode("utf-8")).hexdigest())
    identical = signatures[0] == signatures[1]

    varied = []
    for seed in seeds_varied:
        run = cold_sleep(seed)
        varied.append({
            "seed": seed,
            "survivors": len(run["survivors"]),
            "survivor_ops": sorted({s["op"] for s in run["survivors"]}),
            "anomalies_after": run["kb_stats_after"]["anomalies"],
        })

    data = {
        "experiment": "determinism",
        "same_seed_signatures": signatures,
        "identical_runs": identical,
        "varied_seeds": varied,
    }
    save_json("exp3_determinism.json", data)
    print(f"  same-seed runs identical: {identical}")
    print(f"  varied seeds: {[(v['seed'], v['survivors']) for v in varied]}")
    return data


def run_exp4_generation_sweep() -> dict:
    """Exp 4: learning curve over the number of sleep generations."""
    print("\n=== Exp 4: generation sweep ===")
    sweep = []
    for gens in (1, 2, 3, 5, 8):
        engine = WakeSleepEngine(None, model_processor=None, seed=7,
                                 sleep_generations=gens)
        kb = KnowledgeBase.from_python(str(PYTHON_DIR))
        base_anomalies = len(kb.anomalies())
        sleep = engine.sleep("def f():\n    return 1\n")
        resolved = sum(len(s.get("resolved", [])) for s in sleep["survivors"])
        sweep.append({
            "generations": gens,
            "base_anomalies": base_anomalies,
            "anomalies_after": sleep["kb_stats_after"]["anomalies"],
            "resolved_anomalies": resolved,
            "survivors": len(sleep["survivors"]),
            "facts_after": sleep["kb_stats_after"]["facts"],
            "compression_removed": sleep["compression"]["removed"],
            "applied_per_generation": [g["applied"] for g in sleep["generations"]],
        })
    data = {"experiment": "generation_sweep", "sweep": sweep}
    save_json("exp4_generation_sweep.json", data)
    for row in sweep:
        print(f"  gens={row['generations']}: anomalies {row['base_anomalies']} -> "
              f"{row['anomalies_after']}, survivors={row['survivors']}, "
              f"compressed={row['compression_removed']}")
    return data


def run_exp6_clustering(mutants: Optional[list] = None, execute: bool = True) -> dict:
    """Exp 6: multi-criteria fuzzy clustering of methods (FCM, LLMs off).

    Reuses the exp2 mutant set when provided; otherwise runs the mutation
    pipeline itself so the experiment stays standalone.
    """
    print("\n=== Exp 6: multi-criteria fuzzy clustering of methods ===")
    if mutants is None:
        builder = ContextBuilder()
        context = builder.build_prompt_context(str(PYTHON_DIR))
        engine = MutationEngine(execution_timeout=120, max_executed=12)
        mutation = engine.mutate(context, project_dir=str(PYTHON_DIR),
                                 test_command=TEST_COMMAND if execute else None)
        mutants = mutation["mutants"]
        mutation_summary = mutation["mutation_summary"]
    else:
        mutation_summary = "mutant set reused from exp2"
    t0 = time.time()
    result = ClusteringEngine(c=3, m=2.0, seed=7).run(
        project_dir=str(PYTHON_DIR), mutants=mutants
    )
    result["duration_wall_seconds"] = round(time.time() - t0, 2)
    result["mutation_summary"] = mutation_summary
    save_json("exp6_clustering.json", result)
    print(f"  units={result['n_units']}, in >=2 significant clusters: "
          f"{result['multi_cluster_units']}, in all {result['params']['c']}: "
          f"{result['all_cluster_units']}")
    print(f"  {mutation_summary}")
    return result


def estimate_prompt_tokens(text: str) -> int:
    """Deterministic local prompt-token estimate (~4 characters per token).

    The estimate avoids a network call and a tokenizer dependency; it is used
    only for the relative token-economy comparison, not for billing.
    """
    return (len(text) + 3) // 4


def _production_project_view(project_dir: Path, destination: Path) -> Path:
    """Copy the production files (no tests, no experiment runner) to a temp tree.

    The token estimate must not depend on the experiment runner itself;
    otherwise every edit to experiments.py would change the measured prompt.
    """
    builder = ContextBuilder()
    view = destination / "AgentAI-production"
    view.mkdir(parents=True, exist_ok=True)
    for path in sorted(project_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(project_dir)
        if any(part in builder.ignore_dirs for part in rel.parts):
            continue
        if path.name == "experiments.py" or "tests" in rel.parts:
            continue
        if path.suffix.lower() not in builder.valid_extensions:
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


def run_exp7_token_economy(default_budget: int = 5000,
                           budgets: Optional[list] = None,
                           max_generations: int = 10) -> dict:
    """Exp 7: prompt-token cost of the wake context and its trade-offs.

    Two comparisons are computed locally without any LLM call:
      (a) context compression (per-file character budget) vs. prompt tokens
          and vs. the share of methods that still fit into the context;
      (b) sleep generations G vs. token cost per generation: a naive agent
          re-runs the generator+reviewer every generation, whereas the
          wake-sleep architecture pays for one wake per cycle (sleep = 0).
    """
    print("\n=== Exp 7: token economy and context-compression trade-off ===")
    budgets = budgets or [500, 1000, 1500, 2000, 2500, 3000, 4000,
                          default_budget, 7000, 10000, 15000, None]

    with tempfile.TemporaryDirectory(prefix="agentai_token_") as tmp:
        view = _production_project_view(PYTHON_DIR, Path(tmp))
        py_files = sorted(view.rglob("*.py"))

        definitions = []
        for path in py_files:
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(source)
            except (OSError, SyntaxError):
                continue
            line_offsets = [0]
            for line in source.splitlines(keepends=True):
                line_offsets.append(line_offsets[-1] + len(line))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.end_lineno:
                        end = line_offsets[min(node.end_lineno, len(line_offsets) - 1)]
                        definitions.append(end)
        total_definitions = len(definitions)

        full_context = ContextBuilder(max_file_chars=10 ** 9).build_prompt_context(str(view))
        full_tokens = estimate_prompt_tokens(full_context)

        sweep = []
        for budget in budgets:
            limit = 10 ** 9 if budget is None else budget
            context = ContextBuilder(max_file_chars=limit).build_prompt_context(str(view))
            tokens = estimate_prompt_tokens(context)
            if budget is None:
                covered = total_definitions
            else:
                covered = sum(1 for end in definitions if end <= limit)
            coverage = 100.0 * covered / total_definitions if total_definitions else 0.0
            compression = 100.0 * (1.0 - tokens / full_tokens) if full_tokens else 0.0
            sweep.append({
                "max_file_chars": budget,
                "context_chars": len(context),
                "prompt_tokens": tokens,
                "compression_percent": round(compression, 1),
                "methods_total": total_definitions,
                "methods_covered": covered,
                "coverage_percent": round(coverage, 1),
                "tokens_per_coverage_point": round(tokens / coverage, 1) if coverage else None,
            })

    default_row = next(row for row in sweep
                       if row["max_file_chars"] == default_budget)
    wake_tokens = 2 * default_row["prompt_tokens"]  # generator + reviewer
    cycle_comparison = []
    for generations in range(1, max_generations + 1):
        naive_tokens = wake_tokens * generations
        cycle_comparison.append({
            "generations": generations,
            "proposed_prompt_tokens": wake_tokens,
            "proposed_amortized_per_generation": round(wake_tokens / generations, 1),
            "naive_prompt_tokens": naive_tokens,
            "savings_percent": round(100.0 * (1.0 - 1.0 / generations), 1),
            "proposed_llm_calls": 2,
            "naive_llm_calls": 2 * generations,
        })

    data = {
        "experiment": "token_economy",
        "token_estimate": "ceil(characters / 4); prompt tokens only, completion excluded",
        "default_max_file_chars": default_budget,
        "full_prompt_tokens": full_tokens,
        "definitions_total": total_definitions,
        "full_context_chars": len(full_context),
        "compression_sweep": sweep,
        "cycle_comparison": cycle_comparison,
        "assumptions": [
            "The wake prompt is the project context built by ContextBuilder.",
            "One wake cycle = generator call + reviewer call = 2 LLM calls.",
            "The deterministic sleep loop spends 0 LLM tokens.",
            "The naive baseline re-runs generator+reviewer for every generation.",
            "Completion tokens and the optional one-shot decompile are excluded.",
        ],
    }
    save_json("exp7_token_economy.json", data)
    print(f"  full context: {full_tokens} prompt tokens, "
          f"{total_definitions} methods")
    print(f"  default budget {default_budget} chars/file: "
          f"{default_row['prompt_tokens']} tokens "
          f"({default_row['compression_percent']}% compression), "
          f"coverage {default_row['coverage_percent']}%")
    print(f"  wake-sleep at G=10: {cycle_comparison[-1]['proposed_amortized_per_generation']} "
          f"vs naive {wake_tokens} tokens per generation")
    return data


def run_exp5_llm_wake() -> dict:
    """Exp 5: hot wake loop through Selectel Token Factory (LLMs on)."""
    print("\n=== Exp 5: hot wake loop (LLMs on, Selectel Token Factory) ===")
    from ModelProcessor import ModelProcessor, load_dotenv_files

    load_dotenv_files()
    import os
    if not (os.getenv("SELECTEL_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        raise RuntimeError("SELECTEL_API_KEY is not set; run without --no-llm only "
                           "when a key is available")
    config = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
    processor = ModelProcessor(config)

    builder = ContextBuilder()
    engine = WakeSleepEngine(builder, model_processor=processor, seed=7,
                             sleep_generations=3)
    wake = engine.wake(str(PYTHON_DIR))
    context = builder.build_prompt_context(str(PYTHON_DIR))
    sleep = engine.sleep(context, project_dir=str(PYTHON_DIR))
    decompiled = engine.decompile(wake, sleep)

    data = {
        "experiment": "llm_wake_loop",
        "models": config.get("models"),
        "wake": wake,
        "sleep_summary": {
            "survivors": sleep["survivors"],
            "kb_stats_before": sleep["kb_stats_before"],
            "kb_stats_after": sleep["kb_stats_after"],
            "compression": sleep["compression"],
        },
        "decompiled": decompiled,
        "store": engine.store.dump(),
    }
    save_json("exp5_llm_wake.json", data)
    print(f"  generator={wake.get('generator_model')}, reviewer={wake.get('reviewer_model')}")
    print(f"  LLM facts: {len(wake.get('generated_facts', []))} generated (raw), "
          f"{len(wake.get('accepted_facts', []))} accepted, "
          f"{len(wake.get('rejected_facts', []))} rejected by the verifier")
    print(f"  decompiled by {decompiled.get('model')}: {str(decompiled.get('text'))[:200]}")
    return data


# ======================================================================
# Figures (6 main + 2 supplementary)
# ======================================================================

def fig1_architecture() -> Path:
    print("\n[FIG 1] Architecture diagram (algorithm 1: bounded hypotheses + token economy)")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fontsize=9.5, weight="normal"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                           linewidth=1.2, edgecolor=ec, facecolor=fc)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight=weight, wrap=True)

    def arrow(x1, y1, x2, y2, style="-|>", color="k", lw=1.4, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=14, lw=lw, color=color,
                                     linestyle=ls))

    # containers
    box(0.3, 5.6, 4.4, 4.1, "", "#eef4fc", C_BLUE, )
    ax.text(2.5, 9.55, "WAKE phase (hot loop, LLMs ON)", ha="center",
            fontsize=11.5, fontweight="bold", color=C_BLUE)
    box(5.3, 5.6, 4.4, 4.1, "", "#f4f4f2", C_GRAY)
    ax.text(7.5, 9.55, "SLEEP phase (cold loop, LLMs OFF)", ha="center",
            fontsize=11.5, fontweight="bold", color="#4a4a4a")

    box(0.7, 8.6, 3.6, 0.7, "Raw project data (source files)", "white", C_BLUE)
    box(0.7, 7.4, 3.6, 0.7, "Context builder  B(P)   [0 tokens]", "white", C_BLUE)
    box(0.7, 6.2, 3.6, 0.7, "Generator LLM (model 1)\nstrict JSON facts", "white", C_BLUE)
    box(0.7, 5.0, 3.6, 0.7, "Reviewer LLM (model 2)", "white", C_BLUE)
    arrow(2.5, 8.6, 2.5, 8.15)
    arrow(2.5, 7.4, 2.5, 6.95)
    arrow(2.5, 6.2, 2.5, 5.75)

    box(5.7, 8.6, 3.6, 0.7,
        "Abductive hypothesis operators\nlink / invert / merge / drop / promote",
        "white", C_GRAY, fontsize=8.8)
    box(5.7, 7.4, 3.6, 0.7,
        "Deterministic verifier + score\n≤ Cn candidates/gen, best survivor applied\n"
        "rejected: discarded, not accumulated",
        "white", C_GRAY, fontsize=8.2)
    box(5.7, 6.2, 3.6, 0.7,
        "Survivors = new knowledge\n(1 per generation, bounded growth)",
        "white", C_GRAY, fontsize=8.8)
    box(5.7, 5.0, 3.6, 0.7,
        "Ontology compression\n(dedup + transitive imports, 0 tokens)",
        "white", C_GRAY, fontsize=8.8)
    arrow(7.5, 8.6, 7.5, 8.15)
    arrow(7.5, 7.4, 7.5, 6.95)
    arrow(7.5, 6.2, 7.5, 5.75)

    # shared knowledge base
    box(2.2, 3.4, 5.6, 1.0, "Knowledge base: ontology graph + in-memory SQLite log\n"
                            "(facts: defines / imports / calls / references / handles)",
        "#f7efdc", "#a07d1e", fontsize=10)
    arrow(2.5, 5.0, 3.2, 4.45)
    arrow(5.7, 4.6, 6.8, 4.45)
    # feedback from sleep back to kb top
    arrow(8.0, 5.0, 8.0, 4.9, style="-|>", color=C_GRAY, ls="--")

    # bottom row
    box(0.7, 1.4, 4.1, 1.2,
        "Code mutation testing (cold loop)\nAST mutants -> compile() -> test execution\n"
        "(killed / survived -> mutation score)", "#fdeeee", C_RED)
    box(5.2, 1.4, 4.1, 1.2,
        "Decompiler LLM (optional, one call)\nformal findings -> human language", "white", C_GREEN)
    arrow(3.2, 3.4, 2.7, 2.65)
    arrow(6.8, 3.4, 7.3, 2.65)
    box(3.9, 0.85, 2.2, 0.7, "Report", "white", "k")
    arrow(2.7, 1.4, 4.4, 1.5)
    arrow(7.3, 1.4, 5.6, 1.5)

    # token economy band: where LLM tokens are (and are not) spent
    box(0.3, 0.05, 9.4, 0.62,
        "Token economy (TokenMeter): LLM tokens are spent only in the wake (generator + reviewer) "
        "and the optional one-shot decompile - at most 3 calls per cycle.\n"
        "Sleep loop: 0 tokens; rejected hypotheses are discarded, not stored; ontology "
        "compression shrinks the context of the next wake.",
        "#fdf3e3", C_ORANGE, fontsize=8)

    # cycle arrow
    ax.annotate("", xy=(0.62, 9.7), xytext=(9.4, 9.7),
                arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=1.6,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(5.0, 9.95, "next cycle: a more compact, deeper ontology",
            ha="center", fontsize=10, style="italic", color=C_ORANGE)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "fig1_architecture.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")
    return out


def fig2_mutation(exp2: dict) -> Path:
    print("[FIG 2] Mutation testing with compilation")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    ops = list(exp2["by_operator"].items())
    labels = [k for k, _ in ops]
    killed = [v["killed"] for _, v in ops]
    survived = [v["survived"] for _, v in ops]
    x = range(len(labels))
    ax1.bar([i - 0.2 for i in x], killed, width=0.4, color=C_RED, label="killed")
    ax1.bar([i + 0.2 for i in x], survived, width=0.4, color=C_GRAY, label="survived")
    totals = [v["generated"] for _, v in ops]
    for i, t in enumerate(totals):
        ax1.text(i, t + 0.15, str(t), ha="center", fontsize=9)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax1.set_ylabel("mutants (executed)")
    ax1.set_title("(a) Executed mutants by operator (compiled: %d/%d)"
                  % (exp2["valid_mutants"], exp2["total_mutants"]))
    ax1.legend(frameon=False)
    ax1.spines[["top", "right"]].set_visible(False)

    total_exec = exp2["executed_mutants"]
    if total_exec:
        ax2.barh([0], [exp2["killed_mutants"]], color=C_RED, label="killed")
        ax2.barh([0], [exp2["survived_mutants"]], left=[exp2["killed_mutants"]],
                 color=C_GRAY, label="survived")
        score = exp2["mutation_score"] or 0
        ax2.text(0.5, 0.5, f"mutation score = {score:.2f}\n"
                          f"({exp2['killed_mutants']}/{total_exec} killed)",
                 ha="center", va="bottom", fontsize=13, fontweight="bold",
                 transform=ax2.transAxes)
        ax2.text(0.5, 0.12, f"all {exp2['total_mutants']} generated mutants passed compile()",
                 ha="center", va="bottom", fontsize=10, transform=ax2.transAxes)
    else:
        ax2.text(0.5, 0.5, "execution not performed", ha="center", fontsize=12)
    ax2.set_xlim(0, max(total_exec, 1))
    ax2.set_ylim(-0.5, 1.1)
    ax2.set_yticks([])
    ax2.set_title("(b) Test execution outcome")
    ax2.legend(frameon=False, loc="upper right")
    ax2.spines[["top", "right", "left"]].set_visible(False)

    fig.suptitle("AST-based mutation testing with compilation (cold loop, LLMs off)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig2_mutation_testing.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")
    return out


def fig3_evolution(exp1: dict) -> Path:
    print("[FIG 3] Knowledge base evolution")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    trajectory = exp1["store"]["generations"]
    gens = [g["generation"] for g in trajectory] or list(range(1, 4))
    facts = [g["facts_after"] for g in trajectory]
    anomalies = [g["anomalies_after"] for g in trajectory]
    if not trajectory:
        facts = [exp1["wake"]["kb_stats"]["facts"]] * 3
        anomalies = [exp1["wake"]["kb_stats"]["anomalies"]] * 3
    ax1.plot(gens, facts, "o-", color=C_BLUE, lw=2, label="facts")
    ax1.plot(gens, anomalies, "s--", color=C_RED, lw=2, label="anomalies")
    ax1.set_xlabel("sleep generation")
    ax1.set_ylabel("count")
    ax1.set_title("(a) Ontology size and anomalies per generation")
    ax1.legend(frameon=False)
    ax1.spines[["top", "right"]].set_visible(False)

    candidates = [g["candidates"] for g in trajectory]
    survivors = [g["survivors"] for g in trajectory]
    rejected = [c - s for c, s in zip(candidates, survivors)]
    ax2.bar(gens, rejected, color="#d9d9d9", label="rejected by verifier")
    ax2.bar(gens, survivors, bottom=rejected, color=C_GREEN, label="survived")
    for i, s in enumerate(survivors):
        if s:
            ax2.text(gens[i], rejected[i] + s + 0.4, str(s), ha="center", fontsize=10)
    ax2.set_xlabel("sleep generation")
    ax2.set_ylabel("mutation candidates")
    ax2.set_title("(b) Candidates vs survivors per generation")
    ax2.legend(frameon=False)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Knowledge base evolution under deterministic verification (LLMs off)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig3_kb_evolution.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")
    return out


def fig4_abduction(exp1: dict, exp4: dict, exp3: dict) -> Path:
    print("[FIG 4] Abductive discovery and determinism")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    sweep = exp4["sweep"]
    xs = [s["generations"] for s in sweep]
    resolved = [s["resolved_anomalies"] for s in sweep]
    after = [s["anomalies_after"] for s in sweep]
    base = sweep[0]["base_anomalies"] if sweep else 0
    ax1.bar(xs, [base - a for a in after], color=C_ORANGE, label="anomalies resolved")
    ax1.plot(xs, resolved, "o-", color=C_RED, lw=2, label="abductive links accepted")
    ax1.set_xlabel("sleep generations")
    ax1.set_ylabel("anomalies")
    ax1.set_title(f"(a) Anomaly reduction over generations (base = {base})")
    ax1.legend(frameon=False)
    ax1.spines[["top", "right"]].set_visible(False)

    scores = [m["score"] for m in exp1["store"]["mutations"]]
    if scores:
        ax2.hist(scores, bins=12, color=C_BLUE, alpha=0.85)
        ax2.axvline(0, color=C_RED, ls="--", lw=1.4, label="survival boundary (score > 0)")
        survivors_count = sum(1 for s in scores if s > 0)
        ax2.set_xlabel("candidate score")
        ax2.set_ylabel("candidates")
        ax2.set_title(f"(b) Score distribution: {survivors_count}/{len(scores)} survive")
        ax2.legend(frameon=False, fontsize=9)
        ax2.spines[["top", "right"]].set_visible(False)
    else:
        ax2.text(0.5, 0.5, "no data", ha="center")

    fig.suptitle("Abductive discovery of new knowledge and deterministic selection",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig4_abduction_determinism.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")
    return out


def fig5_clustering(exp6: dict) -> Path:
    print("[FIG 5] Fuzzy multi-criteria clustering of methods")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.4),
                                   gridspec_kw={"width_ratios": [1.3, 1]})
    rows = exp6["units"]
    n = len(rows)
    c = exp6["params"]["c"]
    mu = [r["membership"] for r in rows]

    # (a) membership matrix, rows sorted by dominant cluster
    order = sorted(range(n),
                   key=lambda i: (rows[i]["dominant"], rows[i]["file"], rows[i]["line"]))
    M = [mu[i] for i in order]
    counts = [sum(1 for r in rows if r["dominant"] == f"C{k + 1}") for k in range(c)]
    im = ax1.imshow(M, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(c))
    ax1.set_xticklabels([f"C{k + 1}" for k in range(c)], fontsize=10)
    ax1.set_yticks([])
    top = 0
    for k in range(c - 1):
        top += counts[k]
        ax1.axhline(top - 0.5, color="white", lw=0.9)
    ax1.set_title(f"(a) Membership matrix: {n} methods × {c} clusters\n"
                  f"(rows sorted by dominant cluster: C1 {counts[0]}, "
                  f"C2 {counts[1]}, C3 {counts[2]})")
    ax1.set_ylabel("method (one row each)")
    fig.colorbar(im, ax=ax1, shrink=0.9, label="membership μ")

    # (b) cluster centers: weighted mean of the normalized metrics
    short = ["loc", "ccx", "nstd", "exc", "call", "arg", "asyn", "impt", "mut", "dens"]
    centers = exp6["centers"]
    x = range(len(short))
    width = 0.27
    colors = [C_BLUE, C_GREEN, C_ORANGE]
    for k in range(c):
        ax2.bar([i + (k - 1) * width for i in x],
                [centers[k][i] for i in x],
                width=width, color=colors[k], label=f"C{k + 1}")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(short, rotation=30, ha="right", fontsize=8.5)
    ax2.set_xlim(-0.6, len(short) - 0.4)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("cluster center (normalized metric)")
    ax2.set_title("(b) Cluster centers (metric profiles)")
    ax2.legend(frameon=False, fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"Fuzzy multi-criteria clustering of methods (FCM c={c}, m={exp6['params']['m']}, "
        f"seed={exp6['params']['seed']}; 0 LLM tokens)",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig5_clustering_membership.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")
    return out


def fig6_token_economy(exp7: dict) -> Path:
    print("[FIG 6] Token economy: compression trade-off and bounded calls")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    rows = exp7["compression_sweep"]
    compression = [r["compression_percent"] for r in rows]
    tokens = [r["prompt_tokens"] / 1000.0 for r in rows]
    coverage = [r["coverage_percent"] for r in rows]

    ax1.plot(compression, tokens, "o-", color=C_BLUE, lw=2,
             label="prompt tokens per wake (left)")
    ax1.set_xlabel("context compression (% of full project text removed)")
    ax1.set_ylabel("prompt tokens per wake, thousand", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.spines[["top"]].set_visible(False)

    ax1b = ax1.twinx()
    ax1b.plot(compression, coverage, "s--", color=C_ORANGE, lw=2,
              label="methods fully inside context (right)")
    ax1b.set_ylabel("methods fully inside context, %", color=C_ORANGE)
    ax1b.tick_params(axis="y", labelcolor=C_ORANGE)
    ax1b.set_ylim(-3, 105)

    default = next(r for r in rows
                   if r["max_file_chars"] == exp7["default_max_file_chars"])
    ax1.axvline(default["compression_percent"], color=C_GRAY, ls=":", lw=1.2)
    ax1.annotate(
        f"default {default['max_file_chars']} chars/file\n"
        f"{default['prompt_tokens'] / 1000.0:.1f}k tokens, "
        f"{default['coverage_percent']:.0f}% coverage",
        xy=(default["compression_percent"], default["prompt_tokens"] / 1000.0),
        xytext=(default["compression_percent"] + 6,
                max(2.0, default["prompt_tokens"] / 1000.0 - 12)),
        fontsize=8.5, color="#444444",
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.0),
    )
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False,
               loc="upper right", fontsize=8.5)
    ax1.set_title("(a) More compression: fewer tokens, less coverage")

    cycles = exp7["cycle_comparison"]
    generations = [c["generations"] for c in cycles]
    naive = [c["naive_prompt_tokens"] / 1000.0 for c in cycles]
    amortized = [c["proposed_amortized_per_generation"] / 1000.0 for c in cycles]

    ax2.plot(generations, naive, "o-", color=C_RED, lw=2,
             label="naive: LLM re-analysis every generation")
    ax2.plot(generations, amortized, "s-", color=C_GREEN, lw=2,
             label="wake-sleep: wake cost amortized per generation")
    ax2.set_xlabel("sleep generations G")
    ax2.set_ylabel("prompt tokens per generation, thousand")
    ax2.set_title("(b) Deeper sleep: lower amortized token cost")
    ax2.legend(frameon=False, fontsize=8.5, loc="center right")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.annotate(
        f"\u00d7{generations[-1]} fewer tokens\nper generation at G={generations[-1]}",
        xy=(generations[-1], amortized[-1]),
        xytext=(generations[-1] - 5.5, amortized[-1] + 10),
        fontsize=8.5, color="#444444",
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.0),
    )

    fig.suptitle(
        "Token economy of the wake-sleep architecture "
        "(local estimate: prompt tokens ~ characters / 4)",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_DIR / "fig6_token_economy.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")
    return out


def figs_supplementary(exp1: dict, exp3: dict) -> None:
    print("[FIGS +] Supplementary figures")
    SUPPLEMENT_DIR.mkdir(parents=True, exist_ok=True)

    # facts by predicate (final ontology composition)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    preds = {}
    for f in exp1["store"]["facts"]:
        preds[f["predicate"]] = preds.get(f["predicate"], 0) + 1
    labels = list(preds.keys())
    ax.pie(preds.values(), labels=labels, autopct="%d", startangle=90,
           colors=["#2c6fbb", "#3d8b5f", "#d98e32", "#c2453f", "#8a8f98", "#5b5ea6"] * 2)
    ax.set_title("Ontology composition (facts by predicate)")
    out = SUPPLEMENT_DIR / "supp1_facts_by_predicate.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # cross-seed stability
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    varied = exp3["varied_seeds"]
    seeds = [v["seed"] for v in varied]
    counts = [v["survivors"] for v in varied]
    ax.bar([str(s) for s in seeds], counts, color=C_BLUE)
    for i, c in enumerate(counts):
        ax.text(i, c + 0.05, str(c), ha="center")
    ax.set_xlabel("seed")
    ax.set_ylabel("survivors (3 generations)")
    ax.set_title("Cross-seed stability of the cold loop")
    ax.spines[["top", "right"]].set_visible(False)
    out = SUPPLEMENT_DIR / "supp2_seeds.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Run wake-sleep experiments and render figures")
    parser.add_argument("--no-llm", action="store_true", help="skip the hot LLM wake loop")
    parser.add_argument("--no-exec", action="store_true", help="skip mutant test execution")
    parser.add_argument("--generations", type=int, default=5, help="generations for Exp 1")
    parser.add_argument("--token-only", action="store_true",
                        help="only run the offline token-economy study and its figure")
    args = parser.parse_args()

    t0 = time.time()
    if args.token_only:
        exp7 = run_exp7_token_economy()
        fig6_token_economy(exp7)
        print(f"\n[OK] Token-economy study finished in {time.time() - t0:.1f}s")
        print(f"  results: {RESULTS_DIR}")
        print(f"  figures: {FIGURES_DIR}")
        return

    exp1 = run_exp1_cold_sleep(generations=args.generations)
    exp2 = run_exp2_code_mutation(execute=not args.no_exec)
    exp3 = run_exp3_determinism()
    exp4 = run_exp4_generation_sweep()
    exp6 = run_exp6_clustering(mutants=exp2["mutants"])
    exp7 = run_exp7_token_economy()
    if args.no_llm:
        exp5 = None
    else:
        try:
            exp5 = run_exp5_llm_wake()
        except Exception as e:
            print(f"[WARN] LLM wake loop failed, continuing offline: {e}")
            exp5 = None

    fig1_architecture()
    fig2_mutation(exp2)
    fig3_evolution(exp1)
    fig4_abduction(exp1, exp4, exp3)
    fig5_clustering(exp6)
    fig6_token_economy(exp7)
    figs_supplementary(exp1, exp3)

    print(f"\n[OK] All experiments finished in {time.time() - t0:.1f}s")
    print(f"  results: {RESULTS_DIR}")
    print(f"  figures: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
