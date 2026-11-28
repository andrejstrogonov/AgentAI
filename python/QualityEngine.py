"""Deterministic mutation testing and genetic recommendation helpers.

Recommendation rules, LLM-output mining, candidate fitness and metric
thresholds are declared in the quality DSL (``rules.dsl``) instead of
hardcoded Python rules; see ``dsl.py`` for the grammar.
"""

import random
from typing import Any, Dict, List, Optional

from MutationEngine import MutationEngine
from dsl import QualityDsl

FALLBACK_CANDIDATE = "Add focused tests around error handling and boundary conditions."


class QualityEngine:
    """Run lightweight local quality analysis without an external model."""

    def __init__(self, mutation_engine: Optional[MutationEngine] = None,
                 dsl: Optional[QualityDsl] = None):
        self.mutation_engine = mutation_engine or MutationEngine()
        self.dsl = dsl or QualityDsl.load()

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
        candidates = self.dsl.recommendation_candidates(project_data, results or [])
        population = list(dict.fromkeys(candidates))
        if not population:
            population = [FALLBACK_CANDIDATE]

        fitness = self.dsl.fitness
        generations = []
        for _ in range(3):
            ranked = sorted(population, key=fitness, reverse=True)
            generations.append({"size": len(population), "best_fitness": fitness(ranked[0])})
            parents = ranked[: max(1, min(3, len(ranked)))]
            children = []
            while len(children) < min(8, max(2, len(population))):
                first = random_generator.choice(parents)
                second = random_generator.choice(parents)
                children.append(self._crossover(first, second))
            population = list(dict.fromkeys(parents + children))

        best = max(population, key=fitness)
        return {
            "generation_summary": f"Evolved {len(generations)} generations; best fitness {fitness(best):.2f}.",
            "best_solution": best,
            "recommendations": sorted(dict.fromkeys(population), key=fitness, reverse=True)[:5],
            "generations": generations,
            "fitness": fitness(best),
            "status": "success",
        }

    @staticmethod
    def _crossover(first: str, second: str) -> str:
        first_words = first.rstrip(".").split()
        second_words = second.rstrip(".").split()
        midpoint = max(1, len(first_words) // 2)
        child = " ".join(first_words[:midpoint] + second_words[midpoint:])
        return child.rstrip(".") + "."
