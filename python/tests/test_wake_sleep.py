import pathlib

import unittest

from KnowledgeBase import KnowledgeBase, Verifier
from KnowledgeStore import KnowledgeStore
from MutationEngine import MutationEngine, extract_python_blocks
from WakeSleepEngine import WakeSleepEngine


PYTHON_DIR = str(pathlib.Path(__file__).resolve().parent.parent)


class MutationEngineTests(unittest.TestCase):
    def setUp(self):
        self.code = "\n".join([
            "def is_ready(value):",
            "    if value > 0 and value < 10:",
            "        return True",
            "    return False",
        ])

    def test_mutants_are_generated_and_compiled(self):
        result = MutationEngine().mutate(self.code)
        self.assertEqual(result["status"], "success")
        self.assertGreaterEqual(result["total_mutants"], 3)
        self.assertEqual(result["total_mutants"], len(result["mutants"]))
        self.assertEqual(result["total_mutants"], result["valid_mutants"])
        for mutant in result["mutants"]:
            self.assertTrue(mutant["compiled"])
            self.assertIn(mutant["operator"], {
                "cmp_flip", "cmp_boundary", "bool_swap", "binop_swap",
                "not_removal", "if_negation", "stmt_deletion",
            })

    def test_context_block_extraction(self):
        context = (
            "=== FILE CONTENTS ===\n"
            "\n--- START: demo.py ---\n"
            + self.code + "\n"
            "--- END: demo.py ---\n"
        )
        blocks = extract_python_blocks(context)
        self.assertEqual([path for path, _ in blocks], ["demo.py"])

    def test_execution_not_run_without_test_command(self):
        code = "\n".join([
            "def answer():",
            "    if answer() > 1:",
            "        return 42",
            "    return 0",
        ])
        result = MutationEngine().mutate(code)
        self.assertGreater(result["total_mutants"], 0)
        # No execution requested: everything stays unexecuted.
        self.assertEqual(result["executed"], False)
        self.assertIsNone(result["mutation_score"])


class KnowledgeBaseTests(unittest.TestCase):
    def test_from_python_builds_facts(self):
        kb = KnowledgeBase.from_python(PYTHON_DIR)
        self.assertGreater(len(kb.facts), 10)
        self.assertGreater(len(kb.entities), 5)
        stats = kb.stats()
        self.assertGreater(stats["functions"], 0)
        self.assertGreater(stats["modules"], 0)

    def test_verifier_rejects_bad_facts(self):
        kb = KnowledgeBase()
        kb.add_fact_raw({"subject": "Module:a", "predicate": "defines",
                         "object": "Function:a.py:main"})
        self.assertFalse(kb.add_fact({"subject": "Module:a",
                                      "predicate": "teleports",
                                      "object": "Module:b"}))
        self.assertEqual(kb.last_rejection, "unknown predicate 'teleports'")
        self.assertTrue(kb.add_fact({"subject": "Module:a",
                                     "predicate": "references",
                                     "object": "Module:b"}))

    def test_self_import_contradiction(self):
        kb = KnowledgeBase()
        kb.add_fact_raw({"subject": "Module:a", "predicate": "imports",
                         "object": "Module:a"})
        issues = Verifier.contradictions(kb)
        self.assertTrue(any(i["type"] == "self_import" for i in issues))

    def test_compress_removes_duplicates(self):
        kb = KnowledgeBase()
        kb.add_fact_raw({"subject": "Module:a", "predicate": "imports",
                         "object": "Module:b"})
        kb.add_fact_raw({"subject": "Module:a", "predicate": "imports",
                         "object": "Module:b"})
        compression = kb.compress()
        self.assertEqual(compression["removed"], 1)
        self.assertEqual(len(kb.facts), 1)

    def test_roundtrip_dict(self):
        kb = KnowledgeBase.from_python(PYTHON_DIR)
        data = kb.to_dict()
        restored = KnowledgeBase.from_dict(data)
        self.assertEqual(len(restored.facts), len(kb.facts))
        self.assertEqual(len(restored.entities), len(kb.entities))


class KnowledgeStoreTests(unittest.TestCase):
    def test_store_roundtrip_and_queries(self):
        store = KnowledgeStore()
        run_id = store.start_run("t", "/tmp/x", "wake-sleep", {"seed": 7})
        store.add_fact("Module:a", "imports", "Module:b", phase="wake")
        store.add_fact("Module:b", "calls", "Name:main", phase="sleep")
        entities, facts = store.count()
        self.assertGreaterEqual(entities, 3)
        self.assertEqual(facts, 2)
        store.log_mutation(run_id, 1, "link", "link x -> y", 2.0, True, True,
                           ["anomaly"], [])
        by_op = store.mutations_by_op(run_id)
        self.assertEqual(by_op[0]["op"], "link")
        self.assertEqual(by_op[0]["survivors"], 1)
        dump = store.dump()
        self.assertEqual(len(dump["facts"]), 2)
        store.close()


class WakeSleepEngineTests(unittest.TestCase):
    def _engine(self, seed=7, generations=2):
        return WakeSleepEngine(None, model_processor=None, seed=seed,
                               sleep_generations=generations)

    def test_sleep_cycle_is_deterministic_and_llm_free(self):
        engine1 = self._engine()
        engine1.kb = KnowledgeBase.from_python(PYTHON_DIR)
        sleep1 = engine1.sleep("def f():\n    return 1\n")

        engine2 = self._engine()
        engine2.kb = KnowledgeBase.from_python(PYTHON_DIR)
        sleep2 = engine2.sleep("def f():\n    return 1\n")

        self.assertFalse(sleep1["llm_used"])
        self.assertEqual(sleep1["survivors"], sleep2["survivors"])
        self.assertEqual(sleep1["compression"], sleep2["compression"])
        self.assertEqual(len(sleep1["generations"]), 2)
        self.assertEqual(sleep1["status"], "success")

    def test_sleep_can_discover_new_knowledge(self):
        # An orphan definition must exist in the base ontology for abduction.
        kb = KnowledgeBase.from_python(PYTHON_DIR)
        anomalies = kb.anomalies()
        if not any(a["type"] == "orphan_definition" for a in anomalies):
            self.skipTest("no orphan definition in this codebase")
        engine = self._engine(generations=3)
        engine.kb = kb
        sleep = engine.sleep("def f():\n    return 1\n")
        self.assertGreater(len(sleep["survivors"]), 0)
        applied_ops = {s["op"] for s in sleep["survivors"]}
        self.assertTrue(applied_ops & {"link", "promote"})

    def test_decompile_without_llm(self):
        engine = self._engine()
        engine.kb = KnowledgeBase.from_python(PYTHON_DIR)
        sleep = engine.sleep("def f():\n    return 1\n")
        decompiled = engine.decompile({}, sleep)
        self.assertEqual(decompiled["status"], "success")
        self.assertFalse(decompiled["llm_used"])
        self.assertTrue(decompiled["text"])

    def test_wake_without_llm_builds_baseline(self):
        engine = self._engine()
        wake = engine.wake(PYTHON_DIR)
        self.assertFalse(wake["llm_used"])
        self.assertEqual(wake["status"], "success")
        self.assertGreater(wake["kb_stats"]["facts"], 0)


if __name__ == "__main__":
    unittest.main()
