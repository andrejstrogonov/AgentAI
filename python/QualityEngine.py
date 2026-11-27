"""Deterministic mutation testing and genetic recommendation helpers."""

import random
import re
from typing import Any, Dict, List, Optional

from MutationEngine import MutationEngine


class QualityEngine:
    """Run lightweight local quality analysis without an external model."""

    def __init__(self, mutation_engine: Optional[MutationEngine] = None):
        self.mutation_engine = mutation_engine or MutationEngine()

    def mutation_testing(
        self,
        project_data: str,
        test_command: Optional[str] = None,
        project_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """AST-based mutants, each compile-verified (cold loop).

        When a test command and the project directory are supplied, mutants are
        executed against a temporary project copy and classified killed/survived.
        """
        return self.mutation_engine.mutate(
            project_data or "",
            project_dir=project_dir,
            test_command=test_command,
        )

    def genetic_improvement(
        self, project_data: str, results: List[Dict[str, Any]] = None, seed: int = 7
    ) -> Dict[str, Any]:
        """Evolve actionable recommendations from model output and local signals."""
        random_generator = random.Random(seed)
        candidates = self._recommendation_candidates(project_data, results or [])
        population = list(dict.fromkeys(candidates))
        if not population:
            population = ["Add focused tests around error handling and boundary conditions."]

        generations = []
        for _ in range(3):
            ranked = sorted(population, key=self._fitness, reverse=True)
            generations.append({"size": len(population), "best_fitness": self._fitness(ranked[0])})
            parents = ranked[: max(1, min(3, len(ranked)))]
            children = []
            while len(children) < min(8, max(2, len(population))):
                first = random_generator.choice(parents)
                second = random_generator.choice(parents)
                children.append(self._crossover(first, second))
            population = list(dict.fromkeys(parents + children))

        best = max(population, key=self._fitness)
        return {
            "generation_summary": f"Evolved {len(generations)} generations; best fitness {self._fitness(best):.2f}.",
            "best_solution": best,
            "recommendations": sorted(dict.fromkeys(population), key=self._fitness, reverse=True)[:5],
            "generations": generations,
            "fitness": self._fitness(best),
            "status": "success",
        }

    @staticmethod
    def _recommendation_candidates(project_data: str, results: List[Dict[str, Any]]) -> List[str]:
        text = "\n".join(str(item.get("response") or "") for item in results)
        candidates = [
            line.strip(" -*") for line in text.splitlines()
            if len(line.strip(" -*")) >= 25 and re.search(r"test|fix|error|exception|bug|recommend", line, re.I)
        ]
        if "try:" in project_data or "except" in project_data:
            candidates.append("Add tests for exception paths and verify error messages remain actionable.")
        if "async def" in project_data or "asyncio" in project_data:
            candidates.append("Test async cancellation, timeout, and failure propagation explicitly.")
        if "if " in project_data:
            candidates.append("Cover both branches of each conditional with boundary-value tests.")
        return candidates

    @staticmethod
    def _fitness(candidate: str) -> float:
        score = 0.0
        score += min(len(candidate), 140) / 140
        score += 0.35 if re.search(r"test|tests", candidate, re.I) else 0
        score += 0.25 if re.search(r"error|exception|boundary|async", candidate, re.I) else 0
        return round(score, 4)

    @staticmethod
    def _crossover(first: str, second: str) -> str:
        first_words = first.rstrip(".").split()
        second_words = second.rstrip(".").split()
        midpoint = max(1, len(first_words) // 2)
        child = " ".join(first_words[:midpoint] + second_words[midpoint:])
        return child.rstrip(".") + "."
