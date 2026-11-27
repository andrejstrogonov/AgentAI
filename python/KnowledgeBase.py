"""Deterministic knowledge ontology with a strict verifier.

Cold-loop component of the wake-sleep architecture: the knowledge base is a
directed graph of facts (defines / imports / calls / handles / references /
is_async). Facts are extracted from Python source by a pure AST visitor (no
LLM). The Verifier is a deterministic consistency checker: a fact is admitted
only when it does not contradict the graph (self imports, unresolved calls,
conflicting properties). Anomalies (orphans, unused imports, cycles) drive
abductive mutation during the sleep phase.
"""

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

IGNORED_DIRS = frozenset({
    "__pycache__", ".git", "node_modules", ".venv", "venv", "env", ".env",
    ".pytest_cache", "dist", "build", ".tox", ".idea", ".vscode",
})

KNOWN_STDLIB_MODULES = frozenset({
    "os", "sys", "json", "ast", "re", "io", "random", "logging", "asyncio",
    "pathlib", "typing", "unittest", "subprocess", "tempfile", "shutil",
    "argparse", "datetime", "copy", "math", "functools", "collections",
    "contextlib", "itertools", "string", "time", "abc", "dataclasses",
    "inspect", "pickle", "threading", "queue", "warnings", "builtins",
    "struct", "traceback", "textwrap", "hashlib", "base64", "socket",
    "urllib", "http", "csv", "xml", "html", "email", "locale", "decimal",
    "fractions", "cmath", "operator", "pprint", "dis", "sqlite3",
})

BUILTIN_NAMES = frozenset({
    "print", "len", "range", "isinstance", "issubclass", "getattr", "setattr",
    "hasattr", "delattr", "type", "str", "int", "float", "bool", "list",
    "dict", "set", "tuple", "frozenset", "enumerate", "zip", "map", "filter",
    "sorted", "reversed", "min", "max", "sum", "any", "all", "abs", "round",
    "open", "input", "iter", "next", "hash", "id", "ord", "chr", "bytes",
    "bytearray", "memoryview", "property", "super", "object", "staticmethod",
    "classmethod", "Exception", "ValueError", "TypeError", "KeyError",
    "IndexError", "AttributeError", "ImportError", "FileNotFoundError",
    "RuntimeError", "SyntaxError", "IndentationError", "ZeroDivisionError",
    "AssertionError", "StopIteration", "TimeoutError", "PermissionError",
    "NotImplementedError", "OverflowError", "OSError", "IOError",
    "ConnectionError", "RecursionError", "SystemExit", "GeneratorExit",
    "BaseException", "ModuleNotFoundError", "FileExistsError",
    "NotADirectoryError", "IsADirectoryError", "ProcessLookupError",
    "UnicodeDecodeError", "UnicodeEncodeError",
})

ALLOWED_PREDICATES = frozenset({
    "defines", "imports", "calls", "references", "handles", "is_async",
})


class Verifier:
    """Deterministic consistency checker for knowledge facts (no LLM)."""

    @staticmethod
    def check_fact(fact: Dict[str, Any], kb: "KnowledgeBase") -> Tuple[bool, str]:
        subject = str(fact.get("subject") or "").strip()
        obj = str(fact.get("object") or "").strip()
        predicate = str(fact.get("predicate") or "").strip()
        if not subject or not obj:
            return False, "fact without subject or object"
        if predicate not in ALLOWED_PREDICATES:
            return False, f"unknown predicate '{predicate}'"
        if predicate == "imports" and subject == obj:
            return False, f"module {subject} imports itself"
        if predicate == "is_async":
            for other in kb.facts:
                if (other["subject"] == subject and other["predicate"] == "is_async"
                        and other["object"] != obj):
                    return False, f"conflicts with existing is_async={other['object']} fact"
        return True, "ok"

    @staticmethod
    def contradictions(kb: "KnowledgeBase") -> List[Dict[str, Any]]:
        issues: List[Dict[str, Any]] = []
        defined = kb.defined_names()
        for fact in kb.facts:
            if fact["predicate"] == "imports" and fact["subject"] == fact["object"]:
                issues.append({
                    "type": "self_import",
                    "description": f"{fact['subject']} imports itself",
                })
            if fact["predicate"] == "calls":
                callee = fact["object"].split(":", 1)[1] if fact["object"].startswith("Name:") else None
                if not callee:
                    continue
                if callee in BUILTIN_NAMES or callee in defined:
                    continue
                module = kb.module_of_entity(fact["subject"])
                if module and callee in kb.imported_names.get(module, set()):
                    continue
                issues.append({
                    "type": "unresolved_call",
                    "description": (
                        f"{fact['subject']} calls '{callee}', "
                        "which is not defined, imported or builtin"
                    ),
                })
        return issues


class KnowledgeBase:
    """Directed graph of facts with deterministic admission control."""

    def __init__(self, name: str = "knowledge-base"):
        self.name = name
        self.facts: List[Dict[str, Any]] = []
        self.unparseable: List[Dict[str, Any]] = []
        self.rejected_facts: List[Dict[str, Any]] = []
        self.last_rejection = ""
        self.imported_names: Dict[str, Set[str]] = {}
        self.used_prefixes: Dict[str, Set[str]] = {}
        self.referenced_names: Dict[str, Set[str]] = {}
        self.name_origin: Dict[str, Dict[str, str]] = {}
        self._entities: Set[str] = set()
        self._fact_id = 0

    # ---------- entity registry ----------

    def _register(self, entity: str) -> None:
        self._entities.add(entity)

    @property
    def entities(self) -> Set[str]:
        return set(self._entities)

    def _next_id(self) -> str:
        self._fact_id += 1
        return f"F{self._fact_id}"

    # ---------- fact admission ----------

    def add_fact(self, fact: Dict[str, Any], phase: str = "wake") -> bool:
        """Verified admission (used for LLM-generated and sleep mutations)."""
        ok, reason = Verifier.check_fact(fact, self)
        if not ok:
            self.last_rejection = reason
            self.rejected_facts.append({**fact, "reason": reason})
            return False
        return self.add_fact_raw(fact, source=str(fact.get("source") or "external"), phase=phase)

    def add_fact_raw(self, fact: Dict[str, Any], source: str = "ast", phase: str = "wake") -> bool:
        entry = {
            "id": fact.get("id") or self._next_id(),
            "subject": str(fact["subject"]),
            "predicate": str(fact["predicate"]),
            "object": str(fact["object"]),
            "confidence": float(fact.get("confidence", 1.0)),
            "source": source,
            "phase": phase,
        }
        self.facts.append(entry)
        self._register(entry["subject"])
        self._register(entry["object"])
        return True

    # ---------- derived data ----------

    def defined_names(self) -> Set[str]:
        names: Set[str] = set()
        for fact in self.facts:
            if fact["predicate"] == "defines":
                names.add(fact["object"].rsplit(":", 1)[-1])
        return names

    def module_of_entity(self, entity: str) -> Optional[str]:
        if ":" not in entity:
            return None
        kind = entity.split(":", 1)[0]
        if kind in ("Function", "Class", "Constant"):
            parts = entity.split(":")
            if len(parts) >= 3:
                return Path(parts[1]).stem
        if kind == "Module":
            return entity.split(":", 1)[1]
        return None

    def imported_modules(self) -> Dict[str, Set[str]]:
        result: Dict[str, Set[str]] = {}
        for fact in self.facts:
            if fact["predicate"] == "imports" and fact["object"].startswith("Module:"):
                src = fact["subject"].split(":", 1)[1] if fact["subject"].startswith("Module:") else None
                if src:
                    result.setdefault(src, set()).add(fact["object"].split(":", 1)[1])
        return result

    # ---------- anomalies (drivers of abductive mutation) ----------

    def anomalies(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for entry in self.unparseable:
            items.append({
                "id": f"A{len(items) + 1}", "type": "unparseable_file",
                "description": f"{entry['file']}: {entry['error']}",
            })

        called: Set[str] = set()
        for fact in self.facts:
            if fact["predicate"] == "calls" and fact["object"].startswith("Name:"):
                called.add(fact["object"].split(":", 1)[1])
        defined: Dict[str, str] = {}
        for fact in self.facts:
            if fact["predicate"] == "defines":
                defined[fact["object"].rsplit(":", 1)[-1]] = fact["object"]
        for name, entity in sorted(defined.items()):
            if name in ("main", "<module>") or name in called:
                continue
            items.append({
                "id": f"A{len(items) + 1}", "type": "orphan_definition",
                "entity": entity,
                "description": f"{entity} is defined but never called",
            })

        for module, targets in sorted(self.imported_modules().items()):
            used = self.referenced_names.get(module, set()) | self.used_prefixes.get(module, set())
            origins = self.name_origin.get(module, {})
            for target in sorted(targets):
                names_from_target = {n for n, origin in origins.items() if origin == target}
                if target in used or (names_from_target & used):
                    continue
                items.append({
                    "id": f"A{len(items) + 1}", "type": "unused_import",
                    "description": f"Module:{module} imports Module:{target} but never uses it",
                })

        for cycle in self._find_import_cycles():
            items.append({
                "id": f"A{len(items) + 1}", "type": "import_cycle",
                "description": "import cycle: " + " -> ".join(cycle),
            })
        return items

    def _find_import_cycles(self) -> List[List[str]]:
        graph = self.imported_modules()
        all_targets = set()
        for targets in graph.values():
            all_targets |= targets
        cycles: List[List[str]] = []
        seen_global: Set[frozenset] = set()

        def dfs(node: str, path: List[str], in_path: Set[str]) -> None:
            for nxt in sorted(graph.get(node, ())):
                if nxt == node:
                    continue
                if nxt in in_path:
                    idx = path.index(nxt)
                    cycle = path[idx:] + [nxt]
                    key = frozenset(cycle)
                    if key not in seen_global:
                        seen_global.add(key)
                        cycles.append(cycle)
                elif nxt in all_targets:
                    in_path.add(nxt)
                    dfs(nxt, path + [nxt], in_path)
                    in_path.discard(nxt)

        for start in sorted(graph):
            dfs(start, [start], {start})
        return cycles

    # ---------- compression (ontology refactoring during sleep) ----------

    def compress(self) -> Dict[str, Any]:
        """Remove redundant facts: duplicates and transitively implied imports."""
        before = len(self.facts)
        unique: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, str, str]] = set()
        for fact in self.facts:
            key = (fact["predicate"], fact["subject"], fact["object"])
            if key in seen:
                continue
            seen.add(key)
            unique.append(fact)

        imports = {
            (f["subject"], f["object"]) for f in unique if f["predicate"] == "imports"
        }

        def implied(subject: str, obj: str) -> bool:
            for (x, y) in imports:
                if x == subject and y != obj and (y, obj) in imports:
                    return True
            return False

        reduced = [
            f for f in unique
            if not (f["predicate"] == "imports" and implied(f["subject"], f["object"]))
        ]
        self.facts = reduced
        self._sync_entities()
        return {
            "facts_before": before,
            "facts_after": len(reduced),
            "removed": before - len(reduced),
        }

    def _sync_entities(self) -> None:
        alive: Set[str] = set()
        for fact in self.facts:
            alive.add(fact["subject"])
            alive.add(fact["object"])
        self._entities = alive

    # ---------- statistics / serialization ----------

    def stats(self) -> Dict[str, Any]:
        entities = self.entities
        modules = {e for e in entities if e.startswith("Module:")}
        functions = {e for e in entities if e.startswith("Function:")}
        classes = {e for e in entities if e.startswith("Class:")}
        return {
            "entities": len(entities),
            "facts": len(self.facts),
            "modules": len(modules),
            "functions": len(functions),
            "classes": len(classes),
            "anomalies": len(self.anomalies()),
            "contradictions": len(Verifier.contradictions(self)),
        }

    def to_dict(self) -> Dict[str, Any]:
        referenced: Set[str] = set()
        for fact in self.facts:
            referenced.add(fact["subject"])
            referenced.add(fact["object"])
        return {
            "name": self.name,
            "facts": [dict(f) for f in self.facts],
            "entities": sorted(self._entities),
            "unreferenced_entities": sorted(self._entities - referenced),
            "unparseable": self.unparseable,
            "rejected_facts": self.rejected_facts,
            "stats": self.stats(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeBase":
        kb = cls(data.get("name", "knowledge-base"))
        for fact in data.get("facts", []):
            kb.facts.append(dict(fact))
            kb._register(fact["subject"])
            kb._register(fact["object"])
        for entity in data.get("unreferenced_entities", []):
            kb._register(entity)
        kb._fact_id = len(kb.facts)
        kb.unparseable = data.get("unparseable", [])
        return kb

    # ---------- deterministic construction from Python source ----------

    @classmethod
    def from_python(cls, project_dir: str) -> "KnowledgeBase":
        kb = cls(name=str(Path(project_dir)))
        project = Path(project_dir)
        if not project.exists():
            return kb
        files = []
        for path in sorted(project.rglob("*.py")):
            if any(part in IGNORED_DIRS for part in path.parts):
                continue
            try:
                if path.stat().st_size > 1024 * 1024:
                    continue
            except OSError:
                continue
            files.append(path)
        for path in files:
            rel = str(path.relative_to(project))
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError as exc:
                kb.unparseable.append({"file": rel, "error": f"line {exc.lineno}: {exc.msg}"})
                continue
            kb._register(f"Module:{Path(rel).stem}")
            kb._extract_file(rel, tree)
        return kb

    def _extract_file(self, rel_path: str, tree: ast.AST) -> None:
        _Extractor(self, rel_path, Path(rel_path).stem).visit(tree)


class _Extractor(ast.NodeVisitor):
    """AST visitor that turns Python source into knowledge facts."""

    def __init__(self, kb: KnowledgeBase, rel_path: str, module: str):
        self.kb = kb
        self.rel_path = rel_path
        self.module = module
        self._caller = f"Module:{module}"

    def _add(self, fact: Dict[str, Any]) -> None:
        self.kb.add_fact_raw(fact, source=self.rel_path, phase="ast")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.asname or alias.name.split(".")[0]
            self.kb.imported_names.setdefault(self.module, set()).add(name)
            top = alias.name.split(".")[0]
            self.kb.name_origin.setdefault(self.module, {})[name] = top
            if top != self.module:
                self._add({
                    "subject": f"Module:{self.module}",
                    "predicate": "imports",
                    "object": f"Module:{top}",
                })
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            top = node.module.split(".")[0]
            self.kb.imported_names.setdefault(self.module, set()).add(top)
            self.kb.name_origin.setdefault(self.module, {})[top] = top
            if top != self.module:
                self._add({
                    "subject": f"Module:{self.module}",
                    "predicate": "imports",
                    "object": f"Module:{top}",
                })
        for alias in node.names:
            if alias.name != "*":
                name = alias.asname or alias.name
                self.kb.imported_names.setdefault(self.module, set()).add(name)
                if node.level == 0 and node.module:
                    self.kb.name_origin.setdefault(self.module, {})[name] = node.module.split(".")[0]
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        entity = f"Class:{self.rel_path}:{node.name}"
        self._add({"subject": f"Module:{self.module}", "predicate": "defines", "object": entity})
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._define_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._define_function(node, is_async=True)

    def _define_function(self, node: ast.AST, is_async: bool) -> None:
        entity = f"Function:{self.rel_path}:{node.name}"
        self._add({"subject": f"Module:{self.module}", "predicate": "defines", "object": entity})
        if is_async:
            self._add({"subject": entity, "predicate": "is_async", "object": "True"})
        previous = self._caller
        self._caller = entity
        self.generic_visit(node)
        self._caller = previous

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            self._add({
                "subject": self._caller,
                "predicate": "calls",
                "object": f"Name:{node.func.id}",
            })
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            self.kb.used_prefixes.setdefault(self.module, set()).add(node.func.value.id)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.kb.referenced_names.setdefault(self.module, set()).add(node.id)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            if isinstance(node.type, ast.Name):
                exc = node.type.id
            elif isinstance(node.type, ast.Attribute):
                exc = node.type.attr
            else:
                exc = None
            if exc:
                self._add({"subject": self._caller, "predicate": "handles", "object": f"Exception:{exc}"})
        self.generic_visit(node)
