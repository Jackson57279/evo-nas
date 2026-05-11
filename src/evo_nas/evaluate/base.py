"""Base evaluator interface for evolutionary NAS."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from evo_nas.core.genome import Genome

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result of evaluating a genome.

    Attributes:
        fitness: Primary fitness score (higher is better).
        metrics: Additional evaluation metrics.
        valid: Whether the evaluation was successful.
        error: Error message if evaluation failed.
    """
    fitness: float
    metrics: Dict[str, float] = field(default_factory=dict)
    valid: bool = True
    error: Optional[str] = None


class BaseEvaluator(ABC):
    """Abstract base class for genome evaluators.

    Subclasses must implement the evaluate method, which takes a
    genome and returns an EvaluationResult.
    """

    @abstractmethod
    def evaluate(self, genome: Genome) -> EvaluationResult:
        """Evaluate a genome and return its fitness.

        Args:
            genome: The genome to evaluate.

        Returns:
            EvaluationResult containing fitness and metrics.
        """
        ...

    def evaluate_batch(self, genomes: list[Genome]) -> list[EvaluationResult]:
        """Evaluate a batch of genomes.

        Default implementation evaluates sequentially. Subclasses may
        override for parallel evaluation.

        Args:
            genomes: List of genomes to evaluate.

        Returns:
            List of evaluation results.
        """
        return [self.evaluate(g) for g in genomes]
