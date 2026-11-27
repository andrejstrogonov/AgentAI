"""Two-loop wake-sleep architecture for knowledge analysis.

Wake (hot loop, LLMs ON): a generator LLM compiles raw project data into
strict knowledge facts, a reviewer LLM checks them; every fact is admitted
into the ontology only through the deterministic Verifier.

Sleep (cold loop, LLMs OFF): mutation operators (abductive links, inversion,
merging, dropping, promotion) are applied to the ontology; a pure
deterministic verifier scores each candidate. Only mutations without new
contradictions that explain anomalies survive and become new knowledge.
The ontology is then compressed (refactored) and code-level mutants are
generated and compiled. Zero LLM tokens are spent in this loop.

Decompile: optionally a single LLM call translates the surviving cold-loop
discoveries back into human language.
"""

import copy
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from KnowledgeBase import KnowledgeBase, Verifier
from KnowledgeStore import KnowledgeStore
from MutationEngine import MutationEngine


class WakeSleepEngine:
    """Orchestrates the wake (LLM) and sleep (LLM-off) cycles."""

    def __init__(
        self,
        context_builder,
        model_processor=None,
        seed: int = 7,
        sleep_generations: int = 3,
        candidates_per_generation: int = 32,
        store: Optional[KnowledgeStore] = None,
    ):
        self.context_builder = context_builder
        self.model_processor = model_processor
        self.seed = seed
        self.rng = random.Random(seed)
        self.sleep_generations = max(1, int(sleep_generations))
        self.candidates_per_generation = max(8, int(candidates_per_generation))
        self.mutation_engine = MutationEngine()
        self.store = store or KnowledgeStore()
        self.kb: Optional[KnowledgeBase] = None
        self._run_id: Optional[int] = None

    # ================= WAKE (hot loop, LLMs on) =================

    def wake(self, project_dir: str) -> Dict[str, Any]:
        """Absorb new raw data into the ontology under verifier supervision."""
        start = time.time()
        if self._run_id is None:
            self._run_id = self.store.start_run(
                "wake-sleep", project_dir, "wake-sleep",
                {"seed": self.seed, "generations": self.sleep_generations,
                 "candidates": self.candidates_per_generation},
            )
        kb = KnowledgeBase.from_python(project_dir)
        self.kb = kb

        report: Dict[str, Any] = {
            "phase": "wake",
            "llm_used": False,
            "generator_model": None,
            "reviewer_model": None,
            "generated_facts": [],
            "accepted_facts": [],
            "rejected_facts": [],
            "review": None,
        }

        if self.model_processor is not None:
            report["llm_used"] = True
            try:
                project_context = self.context_builder.build_prompt_context(project_dir)
                generated = self.model_processor.generate_structured_knowledge(project_context)
                if generated.get("status") == "success":
                    report["generator_model"] = generated.get("model")
                    for fact in generated.get("facts", []):
                        if kb.add_fact(fact, phase="llm_wake"):
                            report["accepted_facts"].append(fact)
                        else:
                            report["rejected_facts"].append(
                                {**fact, "reason": kb.last_rejection}
                            )
                    reviewed = self.model_processor.review_structured_knowledge(
                        project_context, report["accepted_facts"]
                    )
                    report["reviewer_model"] = reviewed.get("model")
                    report["review"] = reviewed
            except Exception as exc:  # deterministic baseline is retained
                report["error"] = f"hot loop failed, deterministic baseline retained: {exc}"

        report["kb_stats"] = kb.stats()
        report["duration_seconds"] = round(time.time() - start, 2)
        report["status"] = "success"

        self.store.sync_kb(kb)
        self.store.log_snapshot(
            self._run_id or 0, "wake",
            kb.stats()["entities"], kb.stats()["facts"],
            kb.stats()["anomalies"], kb.stats()["contradictions"],
        )
        return report

    # ================= SLEEP (cold loop, LLMs off) =================

    def sleep(
        self,
        project_context: Optional[str] = None,
        project_dir: Optional[str] = None,
        test_command: Optional[str] = None,
        run_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Evolve the ontology without spending a single LLM token."""
        start = time.time()
        kb = self.kb or KnowledgeBase()
        run_id = run_id or self._run_id or self.store.start_run(
            "sleep", project_dir or "", "wake-sleep",
            {"seed": self.seed,
             "generations": self.sleep_generations,
             "candidates": self.candidates_per_generation},
        )
        self._run_id = run_id

        base_contradictions = {c["description"] for c in Verifier.contradictions(kb)}
        base_anomalies = {a["description"] for a in kb.anomalies()}
        base_stats = kb.stats()
        self.store.set_anomalies(kb.anomalies())

        generations: List[Dict[str, Any]] = []
        survivors: List[Dict[str, Any]] = []

        for gen in range(1, self.sleep_generations + 1):
            candidates = self._generate_candidates(kb)
            results: List[Dict[str, Any]] = []
            for info, apply in candidates:
                mutated = apply(kb)
                new_contradictions = [
                    c["description"]
                    for c in Verifier.contradictions(mutated)
                    if c["description"] not in base_contradictions
                ]
                remaining = {a["description"] for a in mutated.anomalies()}
                resolved = sorted(base_anomalies - remaining)
                score = (
                    2.0 * len(resolved)
                    - 10.0 * len(new_contradictions)
                    + (0.5 if info["op"] in ("link", "promote") and not new_contradictions else 0.0)
                )
                survivor = score > 0 and not new_contradictions
                results.append({
                    **info,
                    "generation": gen,
                    "score": round(score, 2),
                    "resolved": resolved,
                    "new_contradictions": new_contradictions,
                    "survivor": survivor,
                    "_apply": apply,
                })

            best = max(results, key=lambda r: r["score"]) if results else None
            applied = None
            if best is not None and best["survivor"]:
                kb = best["_apply"](kb)
                applied = {k: best[k] for k in
                           ("op", "description", "score", "resolved", "new_contradictions", "generation")}
                survivors.append(applied)
                base_contradictions = {c["description"] for c in Verifier.contradictions(kb)}
                base_anomalies = {a["description"] for a in kb.anomalies()}

            best_index = results.index(best) if best is not None else -1
            for i, item in enumerate(results):
                self.store.log_mutation(
                    run_id, gen, item["op"], item["description"], item["score"],
                    item["survivor"], i == best_index,
                    item["resolved"], item["new_contradictions"],
                )
            self.store.log_generation(
                run_id, gen, len(results),
                sum(1 for r in results if r["survivor"]),
                best["score"] if best else 0.0,
                applied["description"] if applied else None,
                len(kb.facts), len(base_anomalies),
            )
            generations.append({
                "generation": gen,
                "candidates": len(results),
                "survivors": sum(1 for r in results if r["survivor"]),
                "best_score": best["score"] if best else 0.0,
                "applied": applied["description"] if applied else None,
                "facts_after": len(kb.facts),
                "anomalies_after": len(base_anomalies),
            })

        self.kb = kb
        self.store.sync_kb(kb)
        resolved_now = {a["description"] for a in kb.anomalies()}
        self.store.set_anomalies(kb.anomalies(), resolved_ids=base_anomalies - resolved_now)

        contradictions = Verifier.contradictions(kb)
        compression = kb.compress()
        self.store.log_snapshot(
            run_id, "sleep",
            kb.stats()["entities"], kb.stats()["facts"],
            kb.stats()["anomalies"], kb.stats()["contradictions"],
        )

        code_mutations = None
        if project_context:
            code_mutations = self.mutation_engine.mutate(
                project_context, project_dir=project_dir, test_command=test_command
            )

        return {
            "phase": "sleep",
            "llm_used": False,
            "run_id": run_id,
            "generations": generations,
            "survivors": survivors,
            "contradictions": contradictions,
            "anomalies": kb.anomalies(),
            "compression": compression,
            "code_mutations": code_mutations,
            "kb_stats_before": base_stats,
            "kb_stats_after": kb.stats(),
            "duration_seconds": round(time.time() - start, 2),
            "status": "success",
        }

    # ---------- mutation candidates (the abductive engine) ----------

    def _generate_candidates(self, kb: KnowledgeBase) -> List[Tuple[Dict[str, Any], Callable]]:
        candidates: List[Tuple[Dict[str, Any], Callable]] = []
        rng = self.rng
        facts = kb.facts
        if not facts:
            return candidates

        # 1) abductive links: a new call edge that explains an orphan definition
        orphans = [a for a in kb.anomalies() if a["type"] == "orphan_definition"]
        callers = sorted(e for e in kb.entities if e.startswith("Function:"))
        for anomaly in orphans[: max(4, self.candidates_per_generation // 4)]:
            if not callers:
                break
            caller = rng.choice(callers)
            if caller.split(":")[-1] == anomaly["entity"].split(":")[-1]:
                continue
            target = anomaly["entity"].rsplit(":", 1)[-1]
            info = {
                "op": "link",
                "description": (
                    f"link {caller} --calls--> Name:{target} "
                    "(abductive: explains orphan definition)"
                ),
            }
            candidates.append((info, lambda kb_, c=caller, n=target: self._mut_add_call(kb_, c, n)))

        # 2) generic links between previously unrelated entities
        entities = sorted(kb.entities)
        linked = set()
        for f in facts:
            linked.add((f["subject"], f["object"]))
            linked.add((f["object"], f["subject"]))
        for _ in range(self.candidates_per_generation // 4):
            if len(entities) < 2:
                break
            a, b = rng.sample(entities, 2)
            if (a, b) in linked or (b, a) in linked:
                continue
            info = {"op": "link", "description": f"link {a} --references--> {b}"}
            candidates.append((info, lambda kb_, a=a, b=b: self._mut_link(kb_, a, b)))

        # 3) invert: reverse a directed edge (forget a rule's direction)
        if facts:
            sample = rng.sample(facts, min(len(facts), self.candidates_per_generation // 4))
            for fact in sample:
                info = {
                    "op": "invert",
                    "description": f"invert '{fact['predicate']}' edge {fact['subject']} -> {fact['object']}",
                }
                candidates.append((info, lambda kb_, f=fact: self._mut_invert(kb_, f)))

        # 4) drop: forget a fact
        if facts:
            sample = rng.sample(facts, min(len(facts), self.candidates_per_generation // 4))
            for fact in sample:
                info = {
                    "op": "drop",
                    "description": f"drop fact {fact['subject']} -> {fact['object']} ('{fact['predicate']}')",
                }
                candidates.append((info, lambda kb_, f=fact: self._mut_drop(kb_, f)))

        # 5) merge: conflate duplicate functions sharing a short name
        by_name: Dict[str, List[str]] = {}
        for entity in kb.entities:
            if entity.startswith("Function:"):
                by_name.setdefault(entity.rsplit(":", 1)[-1], []).append(entity)
        for name, group in sorted(by_name.items()):
            if len(group) >= 2:
                a, b = group[0], group[1]
                info = {"op": "merge", "description": f"merge {b} into {a} (duplicate name '{name}')"}
                candidates.append((info, lambda kb_, a=a, b=b: self._mut_merge(kb_, a, b)))

        # 6) promote: resolve a Name call into a concrete cross-module reference
        call_facts = [f for f in facts if f["predicate"] == "calls"]
        if call_facts:
            sample = rng.sample(call_facts, min(len(call_facts), self.candidates_per_generation // 4))
            for fact in sample:
                callee = fact["object"].rsplit(":", 1)[-1]
                targets = [
                    e for e in kb.entities
                    if e.startswith("Function:")
                    and e.rsplit(":", 1)[-1] == callee
                    and e != fact["subject"]
                ]
                if targets:
                    target = rng.choice(sorted(targets))
                    info = {
                        "op": "promote",
                        "description": f"promote: {fact['subject']} resolves to {target}",
                    }
                    candidates.append((
                        info, lambda kb_, s=fact["subject"], t=target: self._mut_reference(kb_, s, t)
                    ))

        return candidates[: self.candidates_per_generation]

    # ---------- mutation operators (each returns a fresh copy) ----------

    @staticmethod
    def _fresh(kb: KnowledgeBase) -> KnowledgeBase:
        return copy.deepcopy(kb)

    def _mut_add_call(self, kb: KnowledgeBase, caller: str, name: str) -> KnowledgeBase:
        kb2 = self._fresh(kb)
        kb2.add_fact_raw(
            {"subject": caller, "predicate": "calls", "object": f"Name:{name}",
             "confidence": 0.1, "source": "sleep:link"},
            phase="sleep",
        )
        return kb2

    def _mut_link(self, kb: KnowledgeBase, a: str, b: str) -> KnowledgeBase:
        kb2 = self._fresh(kb)
        kb2.add_fact_raw(
            {"subject": a, "predicate": "references", "object": b,
             "confidence": 0.1, "source": "sleep:link"},
            phase="sleep",
        )
        return kb2

    def _mut_reference(self, kb: KnowledgeBase, s: str, t: str) -> KnowledgeBase:
        kb2 = self._fresh(kb)
        kb2.add_fact_raw(
            {"subject": s, "predicate": "references", "object": t,
             "confidence": 0.3, "source": "sleep:promote"},
            phase="sleep",
        )
        return kb2

    def _mut_invert(self, kb: KnowledgeBase, fact: Dict[str, Any]) -> KnowledgeBase:
        kb2 = self._fresh(kb)
        if fact["predicate"] in ("is_async",):
            kb2.facts = [
                f for f in kb2.facts
                if not (f["subject"] == fact["subject"] and f["predicate"] == fact["predicate"]
                        and f["object"] == fact["object"])
            ]
        else:
            kb2.facts = [
                f for f in kb2.facts
                if not (f["subject"] == fact["subject"] and f["predicate"] == fact["predicate"]
                        and f["object"] == fact["object"])
            ]
            kb2.facts.append({
                "id": f"INV{kb2._fact_id + 1}",
                "subject": fact["object"],
                "predicate": fact["predicate"],
                "object": fact["subject"],
                "confidence": 0.2,
                "source": "sleep:invert",
                "phase": "sleep",
            })
            kb2._fact_id += 1
        return kb2

    def _mut_drop(self, kb: KnowledgeBase, fact: Dict[str, Any]) -> KnowledgeBase:
        kb2 = self._fresh(kb)
        kb2.facts = [
            f for f in kb2.facts
            if not (f["subject"] == fact["subject"] and f["predicate"] == fact["predicate"]
                    and f["object"] == fact["object"])
        ]
        return kb2

    def _mut_merge(self, kb: KnowledgeBase, keep: str, drop: str) -> KnowledgeBase:
        kb2 = self._fresh(kb)
        kb2.facts = [
            {**f, "object": keep} if f["object"] == drop else
            ({**f, "subject": keep} if f["subject"] == drop and f["predicate"] != "defines" else f)
            for f in kb2.facts
        ]
        kb2._entities.discard(drop)
        return kb2

    # ================= DECOMPILE (optional LLM, one-shot) =================

    def decompile(self, wake_report: Dict[str, Any], sleep_report: Dict[str, Any]) -> Dict[str, Any]:
        """Translate cold-loop discoveries into human language."""
        if self.model_processor is not None:
            try:
                out = self.model_processor.decompile_knowledge(wake_report, sleep_report)
                if out.get("status") == "success" and out.get("text"):
                    return out
            except Exception:
                pass
        return {
            "status": "success",
            "model": None,
            "llm_used": False,
            "text": self._decompile_template(wake_report, sleep_report),
        }

    @staticmethod
    def _decompile_template(wake: Dict[str, Any], sleep: Dict[str, Any]) -> str:
        lines = [
            f"Sleep cycle finished with LLMs off: "
            f"{len(sleep.get('generations', []))} generations over the knowledge base."
        ]
        survivors = sleep.get("survivors") or []
        if survivors:
            lines.append("New knowledge candidates that survived deterministic verification:")
            for i, s in enumerate(survivors[:5], 1):
                lines.append(f"  {i}. [{s['op']}] {s['description']} (score {s['score']})")
                for item in s.get("resolved", [])[:2]:
                    lines.append(f"     explains anomaly: {item}")
        else:
            lines.append("No mutation survived verification as new knowledge this cycle; the ontology is stable.")
        contradictions = sleep.get("contradictions") or []
        if contradictions:
            lines.append("Hidden contradictions detected:")
            for c in contradictions[:5]:
                lines.append(f"  - {c['description']}")
        compression = sleep.get("compression") or {}
        if compression.get("removed"):
            lines.append(
                f"Ontology refactoring: {compression['removed']} redundant fact(s) removed "
                f"({compression.get('facts_before')} -> {compression.get('facts_after')})."
            )
        before = sleep.get("kb_stats_before") or {}
        after = sleep.get("kb_stats_after") or {}
        lines.append(
            f"Knowledge base: {before.get('facts', 0)} facts / {before.get('entities', 0)} entities before, "
            f"{after.get('facts', 0)} facts / {after.get('entities', 0)} entities after. "
            "Zero LLM tokens were spent during the sleep phase."
        )
        return "\n".join(lines)
