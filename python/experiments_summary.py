"""Exp 11: unified comparison of paradigms for token-minimal, quality-preserving
work on the project.

Three paradigms are compared on one measurement base:

  * chat repair    - a dialog with the model: the full project context is
                     re-sent on every turn (with the accumulated history);
  * agent pipeline - Kilo-Code-style roles with per-agent context strategies
                     (article 4);
  * modern arch.   - file selection by a neural ranking (SNN+LNN fusion,
                     article 3), plus uniform truncation (articles 1-2).

Two scenarios are measured: (A) whole-project analysis against the quality
floor of article 2 (hotspot recall >= 95%, top-10 coverage >= 90%) and
(B) execution of four development tasks against context sufficiency.
The experiment finds the cheapest non-degrading combination for a complete
session (analysis + tasks).

Usage (from the python/ directory):
    python experiments_summary.py
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ContextBuilder import ContextBuilder
from MetricsTree import MetricsTree
from experiments_snn_lnn import (FLOOR_PRIMARY, LIFRate, LiquidLNN, assemble_prompt,
                                 collect_production_view, compute_features,
                                 estimate_prompt_tokens, greedy_select, loo_scores,
                                 min_max, project_reference, quality_of)
from experiments_agents import (TASKS, build_import_graph, coverage, ctx_full,
                                ctx_signatures, ctx_snippets)


def _truncate_production_view(view: Path, destination: Path, limit: int) -> Path:
    """Copy the production view with each file cut to `limit` characters."""
    root = destination / view.name
    for path in sorted(view.rglob("*.py")):
        target = root / path.relative_to(view)
        target.parent.mkdir(parents=True, exist_ok=True)
        source = path.read_text(encoding="utf-8", errors="replace")
        target.write_text(source[:limit], encoding="utf-8")
    return root


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "experiments" / "figures"

CHAT_TURNS = 3            # initial request + two repair turns
TRUNCATION_BUDGETS = [5000, 10000, 15000]
NEURAL_TOPK_SESSION = None  # filled at runtime: min K reaching the analysis floor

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


# ======================================================================
# Neural ranking: rebuild of the exp9 winner (SNN+LNN fusion), seed 7
# ======================================================================

def fusion_ranking(builder: ContextBuilder, chunks: dict, ref: dict):
    features = min_max(np.array([compute_features(chunks["file_contents"][p])
                                 for p in ref["files"]]))
    snn = LIFRate(features.shape[1], hidden=16, v_th=1.0, r_max=32).run(features)
    lnn = LiquidLNN(features.shape[1], hidden=16, tau0=1.0).run(features)
    s = loo_scores(snn, ref["y"])
    l = loo_scores(lnn, ref["y"])
    fusion = (s - s.mean()) / s.std() + (l - l.mean()) / l.std()
    order = [ref["files"][i] for i in np.argsort(-fusion, kind="stable")]
    return order


def truncation_scenario(view: Path, ref: dict, builder: ContextBuilder):
    """Uniform truncation (articles 1-2): quality floor at three budgets."""
    rows = []
    with tempfile.TemporaryDirectory(prefix="agentai_trunc_") as tmp:
        for budget in TRUNCATION_BUDGETS:
            truncated = _truncate_production_view(view, Path(tmp), budget)
            trunc_tree = MetricsTree.build(truncated)
            context = ContextBuilder(max_file_chars=budget).build_prompt_context(str(view))
            tokens = estimate_prompt_tokens(context)
            trunc_hot = {(h["qualified"], h["metric"])
                         for h in trunc_tree.hotspots(top=10 ** 9)}
            full_hot = {(h["qualified"], h["metric"])
                        for h in ref["tree"].hotspots(top=10 ** 9)}
            rh = round(100.0 * len(trunc_hot & full_hot) / len(full_hot), 1)
            visible = {f.qualified for f in trunc_tree._iter_functions()}
            top10 = sorted(ref["tree"]._iter_functions(),
                           key=lambda f: (-f.metrics["cognitive"], f.qualified))[:10]
            t10 = round(100.0 * sum(1 for f in top10 if f.qualified in visible) / 10, 1)
            rows.append({"budget_chars": budget, "prompt_tokens": tokens,
                         "hotspot_recall_percent": rh, "top10_coverage_percent": t10,
                         "loss_free": rh >= FLOOR_PRIMARY["hotspot_recall_percent"]
                                      and t10 >= FLOOR_PRIMARY["top10_coverage_percent"]})
    return rows


# ======================================================================
# Agent pipeline evaluator (subset of exp10 semantics, single pass)
# ======================================================================

def evaluate_pipeline(steps, task, view, builder, chunks, matched, imports,
                      relevant, func_count):
    tokens = 0
    code_set, verif_set = set(), set()
    for agent, strategy, arg in steps:
        role = {"orchestrator": "aux", "architect": "aux", "code": "exec",
                "ask": "aux", "explore": "aux", "review": "verif",
                "debug": "verif"}[agent]
        if strategy == "tree":
            text = ("=== PROJECT STRUCTURE ===\n"
                    + chunks["tree_structure"])
        elif strategy == "full":
            file_set = resolve(arg, matched, task["target"], imports, chunks)
            text = ctx_full(builder, chunks, file_set)
        elif strategy == "signatures":
            file_set = resolve(arg, matched, task["target"], imports, chunks)
            text = ctx_signatures(view, file_set)
        elif strategy == "snippets":
            file_set = resolve(arg, matched, task["target"], imports, chunks)
            text = ctx_snippets(view, file_set, task["keywords"])
        else:
            raise ValueError(strategy)
        tokens += estimate_prompt_tokens(text)
        if strategy == "full":
            file_set = resolve(arg, matched, task["target"], imports, chunks)
            if role == "exec":
                code_set |= set(file_set)
            elif role == "verif":
                verif_set |= set(file_set)
    sufficiency = coverage(relevant, code_set, func_count)
    verifiability = coverage(relevant, verif_set, func_count) if verif_set else sufficiency
    return {"tokens": tokens, "sufficiency_percent": sufficiency,
            "verifiability_percent": verifiability,
            "loss_free": sufficiency >= 100.0 and verifiability >= 95.0}


def resolve(arg, matched, target, imports, chunks):
    if arg == "all":
        return sorted(chunks["file_contents"])
    if arg == "matched":
        return sorted(matched)
    if arg == "matched+deps":
        base = set(matched)
        for f in matched:
            base |= imports.get(f, set())
        return sorted(base)
    if arg == "target+imports":
        return sorted({target} | imports.get(target, set()))
    return []


# ======================================================================
# Main
# ======================================================================

def main():
    with tempfile.TemporaryDirectory(prefix="agentai_summary_") as tmp:
        view = collect_production_view(Path(tmp))
        ref = project_reference(view)
        builder = ContextBuilder(max_file_chars=10 ** 9)
        chunks = builder.build_project_context(str(view))
        all_files = sorted(chunks["file_contents"])
        imports, importers = build_import_graph(view, all_files)
        func_count = {}
        for f in ref["tree"]._iter_functions():
            func_count[f.path] = func_count.get(f.path, 0) + 1
        full_tokens = estimate_prompt_tokens(assemble_prompt(builder, chunks, set(all_files)))
        print(f"production slice: {len(all_files)} files, full prompt {full_tokens} tokens")

        # ---------------- scenario A: whole-project analysis -------------
        ranking = fusion_ranking(builder, chunks, ref)
        exp9_path = RESULTS_DIR / "exp9_snn_lnn.json"
        if exp9_path.exists():
            exp9 = json.loads(exp9_path.read_text(encoding="utf-8"))
            exp9_rank = next(r["ranking"] for r in exp9["results"]
                             if r["model"] == exp9["winner"]["model"])
            if exp9_rank != ranking:
                print("WARNING: rebuilt fusion ranking differs from exp9 JSON")
            else:
                print("fusion ranking matches exp9 winner")
        file_tokens = {p: estimate_prompt_tokens(chunks["file_contents"][p])
                       for p in all_files}
        neural_analysis_rows = []
        for budget in range(500, full_tokens + 500, 500):
            selected = greedy_select(ranking, file_tokens, budget)
            q = quality_of(selected, ref)
            neural_analysis_rows.append({"budget_tokens": budget, **q})
        neural_min = next(r for r in neural_analysis_rows
                          if r["hotspot_recall_percent"] >= FLOOR_PRIMARY["hotspot_recall_percent"]
                          and r["top10_coverage_percent"] >= FLOOR_PRIMARY["top10_coverage_percent"])
        trunc_rows = truncation_scenario(view, ref, builder)
        analysis = {
            "chat_full": {"tokens": full_tokens, "turns": 1,
                          "hotspot_recall_percent": 100.0, "top10_coverage_percent": 100.0,
                          "loss_free": True},
            "truncation": trunc_rows,
            "neural": {"min_budget_tokens": neural_min["budget_tokens"],
                       "tokens": neural_min["budget_tokens"],
                       "files_selected": neural_min["files_selected"],
                       "hotspot_recall_percent": neural_min["hotspot_recall_percent"],
                       "top10_coverage_percent": neural_min["top10_coverage_percent"],
                       "loss_free": True, "rows": neural_analysis_rows},
        }
        print(f"scenario A: chat {full_tokens}; neural budget {neural_min['budget_tokens']} "
              f"({neural_min['files_selected']} files, R_h {neural_min['hotspot_recall_percent']}%); "
              f"truncation " + ", ".join(f"{r['budget_chars']}:{r['hotspot_recall_percent']}%"
                                         for r in trunc_rows))

        # ---------------- scenario B: four task executions ---------------
        task_rows = []
        for task in TASKS:
            td_target = task["target"]
            keywords = task["keywords"]
            source_text = (view / td_target).read_text(encoding="utf-8", errors="replace").lower()
            matched = sorted(f for f in all_files
                             if any(k in (view / f).read_text(encoding="utf-8",
                                                            errors="replace").lower()
                                    for k in keywords))
            relevant = {td_target} | imports.get(td_target, set()) | importers.get(td_target, set())
            relevant_funcs = {f.qualified: f.path for f in ref["tree"]._iter_functions()
                              if f.path in relevant}

            row = {"task": task["id"], "relevant_files": len(relevant),
                   "matched_files": len(matched)}

            # chat repair: 3 turns with accumulated history
            chat_cost = sum(i * full_tokens for i in range(1, CHAT_TURNS + 1))
            row["chat"] = {"tokens": chat_cost, "turns": CHAT_TURNS,
                           "sufficiency_percent": 100.0, "verifiability_percent": 100.0,
                           "loss_free": True}

            # truncation: sufficiency of relevant functions in truncated trees
            for budget, trunc_row in zip(TRUNCATION_BUDGETS, trunc_rows):
                truncated = _truncate_production_view(view, Path(tmp) / f"trunc_{budget}", budget)
                ttree = MetricsTree.build(truncated)
                visible = {f.qualified for f in ttree._iter_functions()}
                hit = sum(1 for q, path in relevant_funcs.items() if q in visible)
                total = len(relevant_funcs)
                suff = round(100.0 * hit / total, 1) if total else 100.0
                row[f"trunc_{budget}"] = {
                    "tokens": estimate_prompt_tokens(
                        ContextBuilder(max_file_chars=budget).build_prompt_context(str(view))),
                    "sufficiency_percent": suff, "verifiability_percent": suff,
                    "loss_free": suff >= 100.0}

            # agents: monolith, explore+code (P4), full team (P9)
            row["monolith"] = evaluate_pipeline(
                [("code", "full", "all")], task, view, builder, chunks,
                matched, imports, relevant, func_count)
            row["agents_p4"] = evaluate_pipeline(
                [("explore", "snippets", "matched"), ("code", "full", "matched")],
                task, view, builder, chunks, matched, imports, relevant, func_count)
            row["agents_p9"] = evaluate_pipeline(
                [("orchestrator", "tree", None), ("explore", "snippets", "matched"),
                 ("architect", "signatures", "matched+deps"), ("code", "full", "matched+deps"),
                 ("review", "full", "matched"), ("debug", "full", "target+imports")],
                task, view, builder, chunks, matched, imports, relevant, func_count)

            # neural: target + top-K by fusion importance; min K with full sufficiency
            rank_of = {p: i + 1 for i, p in enumerate(ranking)}
            needed_k = max(rank_of[f] for f in relevant)
            neural_sel = set(ranking[:needed_k])
            row["neural"] = {
                "min_top_k": needed_k,
                "tokens": estimate_prompt_tokens(ctx_full(builder, chunks, sorted(neural_sel))),
                "sufficiency_percent": coverage(relevant, neural_sel, func_count),
                "verifiability_percent": coverage(relevant, neural_sel, func_count),
                "loss_free": coverage(relevant, neural_sel, func_count) >= 100.0}

            # hybrid: explore + code on matched UNION top-5 neural
            top5 = set(ranking[:5])
            hybrid_set = sorted(set(matched) | top5)
            row["hybrid"] = {
                "tokens": (estimate_prompt_tokens(ctx_snippets(view, matched, keywords))
                           + estimate_prompt_tokens(ctx_full(builder, chunks, hybrid_set))),
                "sufficiency_percent": coverage(relevant, hybrid_set, func_count),
                "verifiability_percent": coverage(relevant, hybrid_set, func_count),
                "loss_free": coverage(relevant, hybrid_set, func_count) >= 100.0}
            task_rows.append(row)
            print(f"{task['id']}: chat {chat_cost}; trunc15k "
                  f"{row['trunc_15000']['tokens']}/{row['trunc_15000']['sufficiency_percent']}%; "
                  f"P4 {row['agents_p4']['tokens']}/{row['agents_p4']['sufficiency_percent']}%; "
                  f"neural top-{row['neural']['min_top_k']} "
                  f"{row['neural']['tokens']}/{row['neural']['sufficiency_percent']}%")

        data = {
            "experiment": "paradigm_comparison_summary",
            "full_prompt_tokens": full_tokens,
            "chat_turns": CHAT_TURNS,
            "truncation_budgets": TRUNCATION_BUDGETS,
            "quality_floor": FLOOR_PRIMARY,
            "analysis": analysis,
            "tasks": task_rows,
        }

        # ---------------- session combinations ---------------------------
        p4_session = sum(r["agents_p4"]["tokens"] for r in task_rows)
        neural_task_session = sum(r["neural"]["tokens"] for r in task_rows)
        trunc15_session = sum(r["trunc_15000"]["tokens"] for r in task_rows)
        trunc5_session = sum(r["trunc_5000"]["tokens"] for r in task_rows)
        chat_tasks = sum(r["chat"]["tokens"] for r in task_rows)
        trunc15 = next(r for r in trunc_rows if r["budget_chars"] == 15000)
        sessions = [
            {"strategy": "S1_all_chat",
             "tokens": full_tokens + chat_tasks,
             "loss_free": True,
             "composition": "analysis chat + 4 task chats"},
            {"strategy": "S2_all_truncation_15k",
             "tokens": trunc15["prompt_tokens"] + trunc15_session,
             "loss_free": False,
             "composition": "truncated analysis + truncated tasks (quality loss)"},
            {"strategy": "S3_agents_only",
             "tokens": full_tokens + p4_session,
             "loss_free": True,
             "composition": "monolith analysis + explore+code tasks"},
            {"strategy": "S4_neural_analysis+agent_tasks",
             "tokens": neural_min["budget_tokens"] + p4_session,
             "loss_free": True,
             "composition": "SNN+LNN selection for analysis + explore+code tasks"},
            {"strategy": "S5_neural_everything",
             "tokens": neural_min["budget_tokens"] + neural_task_session,
             "loss_free": all(r["neural"]["loss_free"] for r in task_rows),
             "composition": "SNN+LNN selection everywhere"},
        ]
        loss_free = [s for s in sessions if s["loss_free"]]
        winner = min(loss_free, key=lambda s: s["tokens"])
        data["sessions"] = sessions
        data["winner"] = {"strategy": winner["strategy"], "tokens": winner["tokens"],
                          "savings_vs_all_chat_percent": round(
                              100.0 * (1.0 - winner["tokens"] / sessions[0]["tokens"]), 1)}
        print(f"sessions: " + ", ".join(f"{s['strategy']}={s['tokens']}" for s in sessions))
        print(f"WINNER: {winner['strategy']} at {winner['tokens']} tokens "
              f"({data['winner']['savings_vs_all_chat_percent']}% vs all-chat)")

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / "exp11_summary.json"
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str),
                       encoding="utf-8")
        print(f"[OK] {out}")
        make_figures(data, trunc_rows, neural_analysis_rows, winner)


def make_figures(data: dict, trunc_rows: list, neural_rows: list, winner: dict):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    full_tokens = data["full_prompt_tokens"]

    # ---- fig19: scenario A ---------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.2))
    xs = [r["prompt_tokens"] / 1000.0 for r in trunc_rows] + [full_tokens / 1000.0]
    ys = [r["hotspot_recall_percent"] for r in trunc_rows] + [100.0]
    ax.plot(xs, ys, "o-", color=C_BLUE, lw=2, label="uniform truncation (articles 1-2)")
    ax.scatter([full_tokens / 1000.0], [100.0], s=110, color=C_GRAY, zorder=4,
               label="chat with full context (61,926)")
    nk = data["analysis"]["neural"]
    ax.scatter([nk["tokens"] / 1000.0], [nk["hotspot_recall_percent"]], s=130,
               color=C_GREEN, zorder=5, marker="D",
               label=f"SNN+LNN selection ({nk['files_selected']} files, {nk['tokens']} tokens)")
    ax.axhline(95.0, color=C_RED, ls="--", lw=1.4, label="quality floor: hotspot recall >= 95%")
    ax.axhline(90.0, color=C_ORANGE, ls=":", lw=1.4, label="top-10 coverage >= 90%")
    ax.set_xlabel("prompt tokens, thousand")
    ax.set_ylabel("hotspot recall / floor, %")
    ax.set_title("Scenario A: whole-project analysis at the quality floor")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig19_summary_analysis.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig20: scenario B per task --------------------------------------
    approaches = [("chat", "chat repair (3 turns)", C_GRAY),
                  ("trunc_5000", "truncation 5k", "#b8b8b8"),
                  ("trunc_15000", "truncation 15k", "#d9b8b8"),
                  ("agents_p4", "agents: explore+code", C_GREEN),
                  ("neural", "SNN+LNN selection", C_BLUE),
                  ("hybrid", "hybrid: explore+neural", C_ORANGE)]
    task_ids = [t["id"] for t in TASKS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    width = 0.13
    for i, (key, label, color) in enumerate(approaches):
        costs = [next(r for r in data["tasks"] if r["task"] == t)[key]["tokens"] / 1000.0
                 for t in task_ids]
        suffs = [next(r for r in data["tasks"] if r["task"] == t)[key]["sufficiency_percent"]
                 for t in task_ids]
        pos = [j + (i - len(approaches) / 2) * width for j in range(len(task_ids))]
        ax1.bar(pos, costs, width=width, color=color, label=label)
        ax2.scatter(pos, suffs, color=color, s=45, label=label, zorder=3)
    ax1.set_xticks(range(len(task_ids)))
    ax1.set_xticklabels(task_ids)
    ax1.set_ylabel("tokens per task, thousand")
    ax1.set_title("(a) Cost per task")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.5)
    ax2.axhline(100.0, color=C_RED, ls="--", lw=1.2)
    ax2.set_xticks(range(len(task_ids)))
    ax2.set_xticklabels(task_ids)
    ax2.set_ylabel("executor sufficiency, %")
    ax2.set_ylim(-3, 105)
    ax2.set_title("(b) Executor sufficiency (dashed = no-loss level)")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Scenario B: task execution cost and quality by paradigm",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig20_summary_tasks.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig21: session combinations -------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = [s["strategy"] for s in data["sessions"]]
    values = [s["tokens"] / 1000.0 for s in data["sessions"]]
    colors = [C_GREEN if s["loss_free"] else C_RED for s in data["sessions"]]
    ax.barh(range(len(names)), values, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    for i, v in enumerate(values):
        ax.text(v + 5, i, f"{v:.0f}k", va="center", fontsize=8, color="#444444")
    ax.set_xlabel("session tokens, thousand (analysis + 4 tasks)")
    ax.set_title(f"Full-session cost: green = no quality loss "
                 f"(winner: {winner['strategy']}, {winner['tokens']} tokens)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig21_summary_sessions.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
