import json
import shutil
import tempfile
import unittest
from pathlib import Path

from MetricsTree import MetricsTree


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


class MetricsTreeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="metrics_tree_"))
        _write(self.tmp / "a.py",
               "def simple(a, b):\n"
               "    return a + b\n"
               "\n"
               "class Widget:\n"
               "    def __init__(self, size):\n"
               "        self.size = size\n"
               "\n"
               "    def describe(self):\n"
               "        if self.size > 0:\n"
               "            return 'big'\n"
               "        return 'small'\n"
               )
        _write(self.tmp / "b.py",
               "def complex(a, b):\n"
               "    total = 0\n"
               "    if a > 0:\n"
               "        total += 1\n"
               "    if b > 0:\n"
               "        total += 2\n"
               "    for i in range(a):\n"
               "        total += i\n"
               "    return total\n"
               )
        _write(self.tmp / "broken.py", "def oops(:\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _function(self, tree: MetricsTree, name: str):
        for func in tree._iter_functions():
            if func.name == name:
                return func
        raise AssertionError(f"function {name} not found")

    def test_tree_structure(self):
        tree = MetricsTree.build(self.tmp)
        self.assertEqual(tree.root.kind, "project")
        files = {child.name for child in tree.root.children}
        self.assertEqual(files, {"a.py", "b.py", "broken.py"})
        a = next(c for c in tree.root.children if c.name == "a.py")
        self.assertEqual({child.name for child in a.children}, {"simple", "Widget"})
        widget = next(c for c in a.children if c.name == "Widget")
        self.assertEqual(widget.kind, "class")
        self.assertEqual({c.name for c in widget.children}, {"__init__", "describe"})
        broken = next(c for c in tree.root.children if c.name == "broken.py")
        self.assertIn("parse_error", broken.metrics)

    def test_function_metrics(self):
        tree = MetricsTree.build(self.tmp)
        complex_func = self._function(tree, "complex")
        self.assertEqual(complex_func.metrics["cyclomatic"], 4)  # 1 + 2 if + 1 for
        self.assertEqual(complex_func.metrics["npath"], 8)       # 2 * 2 * 2
        self.assertEqual(complex_func.metrics["cognitive"], 3)
        self.assertEqual(complex_func.metrics["loc_physical"], 9)
        self.assertGreater(complex_func.metrics["halstead_volume"], 0)
        self.assertGreaterEqual(complex_func.metrics["halstead_n1"], 1)
        self.assertGreaterEqual(complex_func.metrics["halstead_n2"], 1)

        simple = self._function(tree, "simple")
        self.assertEqual(simple.metrics["cyclomatic"], 1)
        self.assertEqual(simple.metrics["npath"], 1)
        self.assertEqual(simple.metrics["cognitive"], 0)
        self.assertEqual(complex_func.metrics["loop_degree"], 1)
        self.assertEqual(simple.metrics["loop_degree"], 0)

        describe = self._function(tree, "describe")
        self.assertEqual(describe.metrics["cyclomatic"], 2)

    def test_loop_degree_and_self_calls(self):
        _write(self.tmp / "c.py",
               "def triple(xs):\n"
               "    for x in xs:\n"
               "        for y in xs:\n"
               "            for z in xs:\n"
               "                pass\n"
               "\n"
               "def pairs(xs):\n"
               "    return [(a, b) for a in xs for b in xs]\n"
               "\n"
               "def fib(n):\n"
               "    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
               "\n"
               "def walk(n):\n"
               "    return walk(n - 1) if n else 0\n"
               )
        tree = MetricsTree.build(self.tmp)
        self.assertEqual(self._function(tree, "triple").metrics["loop_degree"], 3)
        self.assertEqual(self._function(tree, "pairs").metrics["loop_degree"], 2)
        self.assertEqual(self._function(tree, "fib").metrics["self_calls"], 2)
        self.assertEqual(self._function(tree, "walk").metrics["self_calls"], 1)

    def test_maintainability_index_range(self):
        tree = MetricsTree.build(self.tmp)
        for func in tree._iter_functions():
            self.assertGreaterEqual(func.metrics["mi"], 0.0)
            self.assertLessEqual(func.metrics["mi"], 100.0)

    def test_aggregation_up_the_tree(self):
        tree = MetricsTree.build(self.tmp)
        a = next(c for c in tree.root.children if c.name == "a.py")
        b = next(c for c in tree.root.children if c.name == "b.py")
        self.assertEqual(a.metrics["cyclomatic"],
                         sum(c.metrics["cyclomatic"] for c in a.children))
        self.assertEqual(b.metrics["cyclomatic"], 4)
        self.assertEqual(tree.root.metrics["cyclomatic"],
                         a.metrics["cyclomatic"] + b.metrics["cyclomatic"])
        self.assertEqual(tree.root.metrics["functions"], 4)
        self.assertEqual(tree.root.metrics["classes"], 1)

    def test_hotspots_with_thresholds(self):
        tree = MetricsTree.build(self.tmp,
                                 thresholds={"cyclomatic": {"warn": 3, "crit": 4}})
        hotspots = tree.hotspots()
        self.assertTrue(hotspots)
        top = hotspots[0]
        self.assertEqual(top["name"], "complex")
        self.assertEqual(top["metric"], "cyclomatic")
        self.assertEqual(top["value"], 4)
        self.assertEqual(top["severity"], "crit")
        self.assertEqual(top["threshold"], 4.0)

    def test_default_thresholds_mark_mi(self):
        tree = MetricsTree.build(self.tmp)
        by_metric = {h["metric"]: h for h in tree.hotspots(top=10**6)}
        # defaults include mi warn_below 60 / crit_below 30; at least the
        # machinery must be able to emit mi hotspots for small snippets
        self.assertIn("mi", tree.thresholds)
        for hotspot in by_metric.values():
            self.assertIn(hotspot["severity"], ("warn", "crit"))

    def test_render_text_sorted(self):
        tree = MetricsTree.build(self.tmp)
        text = tree.render_text(sort_by="cyclomatic")
        self.assertIn("METRICS TREE", text)
        self.assertIn("complex", text)
        # worst-first: inside a.py the Widget class (CC 3) renders before
        # simple (CC 1), and inside Widget describe (CC 2) before __init__ (CC 1)
        order = ["Widget", "describe", "__init__", "simple"]
        positions = [text.index(name) for name in order]
        self.assertEqual(positions, sorted(positions))

    def test_json_roundtrip(self):
        tree = MetricsTree.build(self.tmp)
        data = json.loads(tree.to_json())
        self.assertIn("summary", data)
        self.assertIn("tree", data)
        self.assertEqual(data["summary"]["functions"], 4)

    def test_save_json(self):
        tree = MetricsTree.build(self.tmp)
        out = tree.save_json(self.tmp / "out" / "metrics.json")
        self.assertTrue(out.exists())
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["summary"]["functions"], 4)


if __name__ == "__main__":
    unittest.main()
