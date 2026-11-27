"""AST-based mutation testing with compilation.

Cold-loop component of the wake-sleep architecture: deterministic, LLM-free.
The engine extracts Python code blocks from a project context, generates
AST-level operator mutants, compiles every candidate (compile()), and
optionally executes a fixed test command against each mutant to classify it
as killed or survived (real mutation score).
"""

import ast
import copy
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


BLOCK_START = "--- START: "
BLOCK_END = "--- END: "

CMP_FLIP = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Gt: ast.Lt,
    ast.GtE: ast.LtE,
    ast.Lt: ast.Gt,
    ast.LtE: ast.GtE,
}

CMP_BOUNDARY = {
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
}

BOOL_SWAP = {ast.And: ast.Or, ast.Or: ast.And}

BINOP_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div}

OPERATOR_PLANS = (
    ("cmp_flip", 2),
    ("cmp_boundary", 2),
    ("bool_swap", 2),
    ("binop_swap", 2),
    ("not_removal", 1),
    ("if_negation", 2),
    ("stmt_deletion", 3),
)

MAX_MUTANTS_PER_FILE = 24
IGNORE_PATTERNS = (
    "__pycache__", ".git", "node_modules", "venv", ".venv", "env", ".env",
    ".pytest_cache", "dist", "build", ".tox", ".idea", ".vscode",
)


def extract_python_blocks(text: str) -> List[Tuple[str, str]]:
    """Extract Python code blocks from a project context string.

    Context sections produced by ContextBuilder look like:

        --- START: path/to/file.py ---
        <code>
        --- END: path/to/file.py ---

    Only .py sections that parse are returned. When no sections are found the
    whole text is used as a single block (only if it parses).
    """
    blocks: List[Tuple[str, str]] = []
    current_path: Optional[str] = None
    buffer: List[str] = []

    def _flush():
        if current_path is not None and _is_python(current_path):
            code = "\n".join(buffer)
            if _parses(code):
                blocks.append((current_path, code))

    for line in (text or "").splitlines():
        if line.startswith(BLOCK_START) and line.endswith(" ---"):
            _flush()
            current_path = line[len(BLOCK_START):-4].strip()
            buffer = []
        elif line.startswith(BLOCK_END) and line.endswith(" ---"):
            _flush()
            current_path = None
            buffer = []
        elif current_path is not None:
            buffer.append(line)
    _flush()
    if blocks:
        return blocks
    if _parses(text or ""):
        return [("<source>", text)]
    return []


def _is_python(path: str) -> bool:
    return path.lower().endswith(".py")


def _parses(code: str) -> bool:
    try:
        ast.parse(code or "")
        return True
    except (SyntaxError, ValueError):
        return False


def _compiles(code: str) -> bool:
    try:
        compile(code, "<mutant>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


class _SingleMutator(ast.NodeTransformer):
    """Apply exactly one mutation at the (skip+1)-th eligible node."""

    def __init__(self, op: str, skip: int = 0):
        self.op = op
        self.skip = skip
        self.seen = 0
        self.stmt_seen = 0
        self.applied = False
        self.description = ""
        self.line: Optional[int] = None

    def _mark(self) -> bool:
        self.seen += 1
        if self.seen == self.skip + 1:
            self.applied = True
            return True
        return False

    @staticmethod
    def _copy_pos(src: ast.AST, dst: ast.AST) -> None:
        dst.lineno = getattr(src, "lineno", None)
        dst.col_offset = getattr(src, "col_offset", 0)
        if getattr(src, "end_lineno", None) is not None:
            dst.end_lineno = src.end_lineno
            dst.end_col_offset = src.end_col_offset

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        if self.op in ("cmp_flip", "cmp_boundary"):
            mapping = CMP_FLIP if self.op == "cmp_flip" else CMP_BOUNDARY
            first = node.ops[0]
            if type(first) in mapping and self._mark():
                new_ops = list(node.ops)
                new_ops[0] = mapping[type(first)]()
                new_node = ast.Compare(left=node.left, ops=new_ops, comparators=node.comparators)
                self._copy_pos(node, new_node)
                kind = "relational flip" if self.op == "cmp_flip" else "boundary change"
                self.description = f"{type(first).__name__} -> {new_ops[0].__class__.__name__} ({kind})"
                self.line = node.lineno
                return new_node
        return self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        if self.op == "bool_swap" and type(node.op) in BOOL_SWAP:
            if self._mark():
                new_node = ast.BoolOp(op=BOOL_SWAP[type(node.op)](), values=node.values)
                self._copy_pos(node, new_node)
                self.description = f"{type(node.op).__name__} -> {new_node.op.__class__.__name__} (boolean swap)"
                self.line = node.lineno
                return new_node
        return self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        if self.op == "binop_swap" and type(node.op) in BINOP_SWAP:
            if self._mark():
                new_node = ast.BinOp(left=node.left, op=BINOP_SWAP[type(node.op)](), right=node.right)
                self._copy_pos(node, new_node)
                self.description = f"{type(node.op).__name__} -> {new_node.op.__class__.__name__} (arithmetic swap)"
                self.line = node.lineno
                return new_node
        return self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        if self.op == "not_removal" and isinstance(node.op, ast.Not):
            if self._mark():
                self.description = "removed 'not' negation"
                self.line = node.lineno
                return node.operand
        return self.generic_visit(node)

    def visit_If(self, node: ast.If) -> ast.AST:
        if (self.op == "if_negation"
                and not (isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not))):
            if self._mark():
                node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
                self.description = "negated 'if' condition"
                self.line = node.lineno
                return node
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._delete_statement(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._delete_statement(node)

    def _delete_statement(self, node: ast.AST) -> ast.AST:
        if self.op == "stmt_deletion" and not self.applied:
            for idx, stmt in enumerate(node.body):
                self.stmt_seen += 1
                if self.stmt_seen == self.skip + 1 and len(node.body) > 1:
                    self.applied = True
                    self.line = getattr(stmt, "lineno", None)
                    self.description = f"deleted {type(stmt).__name__} at line {self.line}"
                    node.body = [s for i, s in enumerate(node.body) if i != idx]
                    return self.generic_visit(node)
        return self.generic_visit(node)


class MutationEngine:
    """Generate compiled code mutants and optionally execute tests against them."""

    def __init__(self, execution_timeout: int = 120, max_executed: int = 12):
        self.execution_timeout = execution_timeout
        self.max_executed = max_executed

    def mutate(
        self,
        source: str,
        project_dir: Optional[str] = None,
        test_command: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the cold mutation pipeline on a project context or raw code.

        Mutants are AST-level and every reported mutant is compile-verified.
        When ``project_dir`` and ``test_command`` are given, mutants are
        executed against a temporary copy of the project to compute a real
        mutation score.
        """
        start = time.time()
        blocks = extract_python_blocks(source)
        mutants: List[Dict[str, Any]] = []
        for path, code in blocks:
            mutants.extend(self._generate_block_mutants(path, code))
        for index, mutant in enumerate(mutants):
            mutant["id"] = f"M{index + 1}"

        executed_any = False
        if test_command and project_dir and blocks:
            executed_any = self._execute_mutants(project_dir, mutants, test_command)

        compiled = [m for m in mutants if m.get("compiled")]
        executed = [m for m in mutants if m.get("executed")]
        killed = [m for m in mutants if m.get("killed") is True]
        survived = [m for m in mutants if m.get("killed") is False]

        if executed:
            summary = (
                f"Generated {len(mutants)} mutants; {len(compiled)} compiled successfully. "
                f"Executed {len(executed)} against the test suite: "
                f"{len(killed)} killed, {len(survived)} survived."
            )
            if survived:
                findings = (
                    "Surviving mutants indicate test gaps at: "
                    + ", ".join(f"{m['file']}:{m.get('line')}" for m in survived[:10])
                )
            else:
                findings = "All executed mutants were killed by the test suite."
        else:
            summary = (
                f"Generated {len(mutants)} mutants; {len(compiled)} compiled successfully. "
                "Execution skipped: no test command supplied (mutants are compile-verified only)."
            )
            if compiled:
                findings = (
                    "Add targeted tests for: "
                    + ", ".join(f"{m['file']}:{m.get('line')}" for m in compiled[:10])
                )
            else:
                findings = "No supported mutation points found."

        return {
            "mutation_summary": summary,
            "mutation_findings": findings,
            "mutants": mutants,
            "total_mutants": len(mutants),
            "valid_mutants": len(compiled),
            "executed_mutants": len(executed),
            "killed_mutants": len(killed),
            "survived_mutants": len(survived),
            "mutation_score": (len(killed) / len(executed)) if executed else None,
            "executed": bool(executed),
            "files_analyzed": [path for path, _ in blocks],
            "duration_seconds": round(time.time() - start, 3),
            "status": "success" if blocks else "no_python_code",
        }

    def _generate_block_mutants(self, path: str, code: str) -> List[Dict[str, Any]]:
        mutants: List[Dict[str, Any]] = []
        try:
            original = ast.parse(code)
        except (SyntaxError, ValueError):
            return mutants
        for op, max_skip in OPERATOR_PLANS:
            for skip in range(max_skip):
                if len(mutants) >= MAX_MUTANTS_PER_FILE:
                    break
                tree = copy.deepcopy(original)
                mutator = _SingleMutator(op, skip)
                try:
                    mutator.visit(tree)
                except Exception:
                    continue
                if not mutator.applied:
                    break
                source = ast.unparse(tree)
                if not _compiles(source):
                    continue
                mutants.append({
                    "file": path,
                    "line": mutator.line,
                    "operator": op,
                    "change": mutator.description,
                    "compiled": True,
                    "executed": False,
                    "killed": None,
                    "code": source,
                })
        return mutants

    def _execute_mutants(
        self, project_dir: str, mutants: List[Dict[str, Any]], test_command: str
    ) -> bool:
        """Run the test suite against mutants in one temporary project copy."""
        base = Path(tempfile.mkdtemp(prefix="agentai_mutant_"))
        try:
            target = base / "project"
            shutil.copytree(
                project_dir, target,
                ignore=shutil.ignore_patterns(*IGNORE_PATTERNS),
            )
            executed = 0
            for mutant in mutants:
                if executed >= self.max_executed:
                    break
                rel = mutant["file"]
                if rel == "<source>":
                    continue
                file_path = target / rel
                if not file_path.exists():
                    continue
                original_text = file_path.read_text(encoding="utf-8")
                file_path.write_text(mutant["code"], encoding="utf-8")
                mutant["executed"] = True
                executed += 1
                try:
                    proc = subprocess.run(
                        test_command, shell=True, cwd=str(target),
                        capture_output=True, timeout=self.execution_timeout,
                    )
                    mutant["killed"] = proc.returncode != 0
                    mutant["execution_detail"] = f"test exit code {proc.returncode}"
                except subprocess.TimeoutExpired:
                    mutant["killed"] = True
                    mutant["execution_detail"] = "test run timed out (treated as killed)"
                except Exception as exc:
                    mutant["killed"] = None
                    mutant["execution_detail"] = f"execution error: {exc}"
                finally:
                    file_path.write_text(original_text, encoding="utf-8")
            return executed > 0
        finally:
            shutil.rmtree(base, ignore_errors=True)
