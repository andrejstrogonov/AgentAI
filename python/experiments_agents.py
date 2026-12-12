"""Exp 10: multi-agent pipelines (Kilo-Code-style roles) for token-minimal,
quality-preserving work on the project.

Agents are modeled after the Kilo Code tool: the main orchestrator, the
Architect/Code/Ask/Debug modes, and the explore/general subagents; a review
agent is added as an extension. Every agent has a deterministic context
strategy (project tree, AST signatures, keyword snippets, whole files, the
full project). No LLM is called: the token cost of each agent call is the
local prompt-token estimate of the actually assembled context, and quality
is the function-level coverage of the task-relevant file set (ground truth =
the target file plus its direct import closure) by the executor's and the
verifiers' contexts.

Usage (from the python/ directory):
    python experiments_agents.py
"""

import ast
import json
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ContextBuilder import ContextBuilder
from MetricsTree import MetricsTree
from TokenMeter import TokenMeter
from experiments_snn_lnn import (assemble_prompt, collect_production_view,
                                 estimate_prompt_tokens)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "experiments" / "figures"

VERIFICATION_FLOOR = 95.0  # verifiers must see >= this share of relevant functions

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
# Tasks: deterministic work items with a ground-truth relevant file set
# ======================================================================

TASKS = [
    {
        "id": "T1",
        "title": "Fix token-accounting bug (TokenMeter)",
        "target": "TokenMeter.py",
        "keywords": ["token", "meter", "usage"],
    },
    {
        "id": "T2",
        "title": "Extend MetricsTree with new metrics",
        "target": "MetricsTree.py",
        "keywords": ["metrics", "cyclomatic", "hotspot"],
    },
    {
        "id": "T3",
        "title": "Optimize context assembly (ContextBuilder)",
        "target": "ContextBuilder.py",
        "keywords": ["context", "prompt", "builder"],
    },
    {
        "id": "T4",
        "title": "Refactor wake-sleep cycle (WakeSleepEngine)",
        "target": "WakeSleepEngine.py",
        "keywords": ["wake", "sleep", "generation"],
    },
]


# ======================================================================
# Static analysis helpers (AST, deterministic)
# ======================================================================

def build_import_graph(view: Path, files: list) -> tuple:
    """File-level import edges restricted to the production slice."""
    names = {Path(f).name: f for f in files}
    imports = {f: set() for f in files}
    importers = {f: set() for f in files}
    for f in files:
        try:
            tree = ast.parse((view / f).read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                target = names.get(mod.split(".")[0] + ".py")
                if target and target != f:
                    imports[f].add(target)
                    importers[target].add(f)
    return imports, importers


def extract_signatures(source: str) -> str:
    """One line per import / class / function definition (AST-based)."""
    lines = source.splitlines()
    keep = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                             ast.Import, ast.ImportFrom)):
            text = lines[node.lineno - 1].rstrip()
            if text.lstrip().startswith("@"):  # decorator line, take the next one
                text = lines[node.lineno].rstrip() if node.lineno < len(lines) else text
            keep.append((node.lineno, text))
    keep.sort()
    return "\n".join(text for _, text in keep)


def extract_snippets(source: str, keywords: list) -> str:
    """Full source segments of functions whose body matches any keyword."""
    lines = source.splitlines()
    out = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            segment = "\n".join(lines[node.lineno - 1:node.end_lineno])
            low = segment.lower()
            if any(k in low for k in keywords):
                out.append((node.lineno, segment))
    out.sort()
    return "\n\n".join(seg for _, seg in out)


# ======================================================================
# Context strategies
# ======================================================================

def ctx_structure(builder: ContextBuilder, chunks: dict) -> str:
    parts = [
        "=== PROJECT ANALYSIS ===\n",
        f"Project: {chunks['metadata'].get('project_name', 'Unknown')}\n\n",
        "=== PROJECT STRUCTURE ===\n",
        chunks["tree_structure"],
    ]
    return "".join(parts)


def ctx_full(builder: ContextBuilder, chunks: dict, files: list) -> str:
    return assemble_prompt(builder, chunks, set(files))


def ctx_signatures(view: Path, files: list) -> str:
    blocks = []
    for f in sorted(files):
        source = (view / f).read_text(encoding="utf-8", errors="replace")
        blocks.append(f"--- SIGNATURES: {f} ---\n{extract_signatures(source)}")
    return "=== FILE SIGNATURES ===\n" + "\n".join(blocks)


def ctx_snippets(view: Path, files: list, keywords: list) -> str:
    blocks = []
    for f in sorted(files):
        source = (view / f).read_text(encoding="utf-8", errors="replace")
        snippets = extract_snippets(source, keywords)
        if snippets:
            blocks.append(f"--- SNIPPETS: {f} ---\n{snippets}")
    return "=== SEARCH SNIPPETS ===\n" + "\n".join(blocks)


# ======================================================================
# Agent roles (Kilo Code modes/subagents + invented review agent)
# ======================================================================

AGENT_ROLES = {
    "orchestrator": "aux",      # main session: plans and delegates
    "architect": "aux",         # Architect mode: design over signatures
    "code": "exec",             # Code mode: the executor
    "ask": "aux",               # Ask mode: documentation answers
    "debug": "verif",           # Debug mode: reproduces/isolates failures
    "explore": "aux",           # explore subagent: search, returns snippets
    "review": "verif",          # invented: diff review over change sites
}

# Pipelines: ordered (agent, strategy, file-set) steps.
# File-set args: 'all' | 'matched' | 'matched+deps' | 'target+imports'
PIPELINES = [
    ("P1_monolith", [("code", "full", "all")]),
    ("P2_code+debug_full", [("code", "full", "all"), ("debug", "full", "all")]),
    ("P3_orch+code_full", [("orchestrator", "tree", None), ("code", "full", "all")]),
    ("P4_explore+code_matched",
     [("explore", "snippets", "matched"), ("code", "full", "matched")]),
    ("P5_explore+deps+code",
     [("explore", "snippets", "matched"), ("code", "full", "matched+deps")]),
    ("P6_explore+deps+code+review_target",
     [("explore", "snippets", "matched"), ("code", "full", "matched+deps"),
      ("review", "full", "matched")]),
    ("P7_explore+deps+code+debug",
     [("explore", "snippets", "matched"), ("code", "full", "matched+deps"),
      ("debug", "full", "target+imports")]),
    ("P8_orch+explore+deps+code+review",
     [("orchestrator", "tree", None), ("explore", "snippets", "matched"),
      ("code", "full", "matched+deps"), ("review", "full", "matched")]),
    ("P9_full_team",
     [("orchestrator", "tree", None), ("explore", "snippets", "matched"),
      ("architect", "signatures", "matched+deps"), ("code", "full", "matched+deps"),
      ("review", "full", "matched"), ("debug", "full", "target+imports")]),
    ("P10_explore+deps+architect+code_sig",
     [("explore", "snippets", "matched"), ("architect", "signatures", "matched+deps"),
      ("code", "signatures", "matched+deps")]),
    ("P11_explore+code_sig",
     [("explore", "snippets", "matched"), ("code", "signatures", "matched")]),
    ("P12_explore+deps+code+review_full",
     [("explore", "snippets", "matched"), ("code", "full", "matched+deps"),
      ("review", "full", "matched+deps")]),
    ("P13_orch+explore+deps+code",
     [("orchestrator", "tree", None), ("explore", "snippets", "matched"),
      ("code", "full", "matched+deps")]),
    ("P14_explore+deps+code+ask",
     [("explore", "snippets", "matched"), ("code", "full", "matched+deps"),
      ("ask", "signatures", "all")]),
]


def resolve_set(arg, all_files, matched, target, imports):
    if arg == "all":
        return list(all_files)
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


def coverage(relevant: set, seen: set, func_count: dict) -> float:
    total = sum(func_count[f] for f in relevant)
    if not total:
        return 100.0
    hit = sum(func_count[f] for f in relevant if f in seen)
    return round(100.0 * hit / total, 1)


# ======================================================================
# Experiment
# ======================================================================

def main():
    meter = TokenMeter(default_scenario="agents")
    with tempfile.TemporaryDirectory(prefix="agentai_agents_") as tmp:
        view = collect_production_view(Path(tmp))
        all_files = sorted(p.name for p in view.glob("*.py"))
        builder = ContextBuilder(max_file_chars=10 ** 9)
        chunks = builder.build_project_context(str(view))
        imports, importers = build_import_graph(view, all_files)
        full_tree = MetricsTree.build(view)
        func_count = {}
        for f in full_tree._iter_functions():
            func_count[f.path] = func_count.get(f.path, 0) + 1

        full_tokens = estimate_prompt_tokens(assemble_prompt(builder, chunks, set(all_files)))
        sig_tokens = {f: estimate_prompt_tokens(ctx_signatures(view, [f])) for f in all_files}
        print(f"production slice: {len(all_files)} files, full prompt {full_tokens} tokens")

        # per-task ground truth and search results
        task_data = {}
        for task in TASKS:
            target = task["target"]
            keywords = task["keywords"]
            matched = sorted(f for f in all_files
                             if any(k in (view / f).read_text(encoding="utf-8",
                                                            errors="replace").lower()
                                    for k in keywords))
            assert target in matched, f"{task['id']}: target not found by search"
            relevant = {target} | imports.get(target, set()) | importers.get(target, set())
            task_data[task["id"]] = {
                "matched": matched, "relevant": sorted(relevant),
                "deps_added": sorted(set(relevant) - set(matched)),
            }
            print(f"{task['id']} {target}: matched {len(matched)}, relevant "
                  f"{len(relevant)} (search missed {len(set(relevant) - set(matched))} "
                  f"of relevant files)")

        # evaluate pipelines
        results = []
        for name, steps in PIPELINES:
            meter.reset()
            per_task = []
            for task in TASKS:
                td = task_data[task["id"]]
                matched, relevant = td["matched"], set(td["relevant"])
                tokens = 0
                code_set, verif_set = set(), set()
                calls = []
                for agent, strategy, arg in steps:
                    role = AGENT_ROLES[agent]
                    if strategy == "tree":
                        text = ctx_structure(builder, chunks)
                    elif strategy == "full":
                        file_set = resolve_set(arg, all_files, matched, task["target"], imports)
                        text = ctx_full(builder, chunks, file_set)
                    elif strategy == "signatures":
                        file_set = resolve_set(arg, all_files, matched, task["target"], imports)
                        text = ctx_signatures(view, file_set) if file_set else ctx_structure(builder, chunks)
                    elif strategy == "snippets":
                        file_set = resolve_set(arg, all_files, matched, task["target"], imports)
                        text = ctx_snippets(view, file_set, task["keywords"])
                    else:
                        raise ValueError(strategy)
                    call_tokens = estimate_prompt_tokens(text)
                    tokens += call_tokens
                    meter.record(step=agent, model="simulated",
                                 prompt_tokens=call_tokens, duration=0.0)
                    calls.append({"agent": agent, "strategy": strategy, "set": arg,
                                  "tokens": call_tokens})
                    # only whole-file (full-text) contexts expose function bodies
                    if strategy == "full":
                        file_set_for_role = resolve_set(arg, all_files, matched,
                                                        task["target"], imports)
                    else:
                        file_set_for_role = []
                    if role == "exec":
                        code_set |= set(file_set_for_role)
                    elif role == "verif":
                        verif_set |= set(file_set_for_role)
                sufficiency = coverage(relevant, code_set, func_count)
                verifiability = (coverage(relevant, verif_set, func_count)
                                 if verif_set else sufficiency)  # self-verification
                per_task.append({
                    "task": task["id"],
                    "tokens": tokens,
                    "calls": calls,
                    "sufficiency_percent": sufficiency,
                    "verifiability_percent": verifiability,
                    "loss_free": sufficiency >= 100.0 and verifiability >= VERIFICATION_FLOOR,
                })
            row = {
                "pipeline": name,
                "agents": [a for a, _, _ in steps],
                "per_task": per_task,
                "session_tokens": sum(t["tokens"] for t in per_task),
                "loss_free_all": all(t["loss_free"] for t in per_task),
                "worst_sufficiency": min(t["sufficiency_percent"] for t in per_task),
                "worst_verifiability": min(t["verifiability_percent"] for t in per_task),
            }
            results.append(row)
            print(f"  {name:<40} session {row['session_tokens']:>7} tok, "
                  f"suff {row['worst_sufficiency']:>5}%, "
                  f"verif {row['worst_verifiability']:>5}%, "
                  f"loss-free {row['loss_free_all']}")

        baseline = next(r for r in results if r["pipeline"] == "P1_monolith")
        loss_free = [r for r in results if r["loss_free_all"]]
        winner = min(loss_free, key=lambda r: r["session_tokens"])
        data = {
            "experiment": "agent_pipelines_token_economy",
            "full_prompt_tokens": full_tokens,
            "sig_tokens": sig_tokens,
            "verification_floor": VERIFICATION_FLOOR,
            "agent_roles": AGENT_ROLES,
            "task_data": {k: {"matched": v["matched"], "relevant": v["relevant"],
                              "deps_added": v["deps_added"]}
                          for k, v in task_data.items()},
            "results": results,
            "baseline_session_tokens": baseline["session_tokens"],
            "winner": {
                "pipeline": winner["pipeline"],
                "session_tokens": winner["session_tokens"],
                "savings_vs_baseline_percent": round(
                    100.0 * (1.0 - winner["session_tokens"] / baseline["session_tokens"]), 1),
                "per_task": winner["per_task"],
            },
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / "exp10_agents.json"
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str),
                       encoding="utf-8")
        print(f"[OK] {out}")
        print(f"WINNER: {winner['pipeline']} at {winner['session_tokens']} tokens "
              f"({data['winner']['savings_vs_baseline_percent']}% vs baseline)")
        report = meter.by_scenario()
        print(f"TokenMeter scenarios: {list(report)}")

        make_figures(data)


def make_figures(data: dict):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = data["results"]
    baseline = next(r for r in results if r["pipeline"] == "P1_monolith")
    winner = next(r for r in results
                  if r["pipeline"] == data["winner"]["pipeline"])

    # ---- fig16: session tokens per pipeline ----------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [r["pipeline"] for r in results]
    values = [r["session_tokens"] / 1000.0 for r in results]
    colors = [C_GREEN if r["loss_free_all"] else C_RED for r in results]
    ax.barh(range(len(names)), values, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(baseline["session_tokens"] / 1000.0, color="k", ls="--", lw=1.4,
               label=f"baseline monolith ({baseline['session_tokens']} tokens)")
    ax.axvline(winner["session_tokens"] / 1000.0, color=C_ORANGE, ls=":", lw=1.8,
               label=f"winner ({winner['session_tokens']} tokens)")
    for i, v in enumerate(values):
        ax.text(v + 1, i, f"{v:.0f}k", va="center", fontsize=7.5, color="#444444")
    ax.set_xlabel("session tokens, thousand (4 tasks)")
    ax.set_title(f"Session token cost by agent pipeline "
                 f"(green = no quality loss, red = quality loss)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig16_agent_pipelines_tokens.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig17: quality heatmaps ---------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    task_ids = [t["id"] for t in TASKS]
    for ax, key, title in ((ax1, "sufficiency_percent",
                            "(a) Executor context sufficiency, %"),
                           (ax2, "verifiability_percent",
                            "(b) Verification coverage, %")):
        matrix = [[t[key] for t in r["per_task"]] for r in results]
        im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
        ax.set_xticks(range(len(task_ids)))
        ax.set_xticklabels(task_ids, fontsize=9)
        ax.set_yticks(range(len(results)))
        ax.set_yticklabels([r["pipeline"] for r in results], fontsize=7.5)
        ax.set_title(title)
        for i in range(len(results)):
            for j in range(len(task_ids)):
                ax.text(j, i, f"{matrix[i][j]:.0f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=[ax1, ax2], shrink=0.85, label="%")
    fig.suptitle("Task-relevant function coverage by pipeline and task",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_DIR / "fig17_agent_pipelines_quality.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")

    # ---- fig18: Pareto scatter ------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    for r in results:
        x = r["session_tokens"] / 1000.0
        y = r["worst_sufficiency"]
        color = C_GREEN if r["loss_free_all"] else C_RED
        marker = "o" if r["worst_verifiability"] >= VERIFICATION_FLOOR else "x"
        ax.scatter(x, y, s=60, color=color, marker=marker, zorder=3)
        short = r["pipeline"].split("_", 1)[1] if "_" in r["pipeline"] else r["pipeline"]
        ax.annotate(short, (x, y), fontsize=7, xytext=(4, 4),
                    textcoords="offset points")
    ax.axhline(100.0, color=C_GRAY, ls="--", lw=1.0)
    ax.set_xlabel("session tokens, thousand (4 tasks)")
    ax.set_ylabel("worst-case executor sufficiency, %")
    ax.set_title("Token cost vs quality: green circles = loss-free pipelines,\n"
                 "red crosses = quality loss; dotted vertical - winner")
    ax.axvline(winner["session_tokens"] / 1000.0, color=C_ORANGE, ls=":", lw=1.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "fig18_agent_pipelines_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
