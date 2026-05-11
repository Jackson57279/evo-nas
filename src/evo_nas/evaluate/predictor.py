"""Performance predictor (surrogate model) for cheap pre-screening of architectures.

The surrogate predictor uses a simple ML model (random forest) trained on
previously evaluated genomes to predict performance of new architectures
without expensive training.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from evo_nas.core.genome import Genome
from evo_nas.evaluate.base import BaseEvaluator, EvaluationResult

logger = logging.getLogger(__name__)


class SurrogatePredictor(BaseEvaluator):
    """Lightweight surrogate model that predicts architecture performance.

    Uses a simple ensemble (random forest) trained on (genome_features, fitness)
    pairs from previous evaluations. Enables cheap pre-screening of candidates.

    Attributes:
        min_train_samples: Minimum samples before predictions are used.
        use_prediction: Whether to use prediction or fall back to real eval.
    """

    def __init__(
        self,
        min_train_samples: int = 10,
        use_prediction: bool = True,
    ) -> None:
        self.min_train_samples = min_train_samples
        self.use_prediction = use_prediction
        self._train_features: List[np.ndarray] = []
        self._train_targets: List[float] = []
        self._model: Any = None  # sklearn RandomForestRegressor or None

    def update(
        self, genome: Genome, fitness: float, metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """Update the surrogate model with a new evaluation result.

        Args:
            genome: The evaluated genome.
            fitness: The fitness value.
            metrics: Additional metrics (unused but kept for interface compatibility).
        """
        features = self._extract_features(genome)
        self._train_features.append(features)
        self._train_targets.append(fitness)
        self._retrain()

    def update_batch(
        self, results: List[tuple[Genome, float]]
    ) -> None:
        """Update the surrogate model with a batch of evaluations.

        Args:
            results: List of (genome, fitness) tuples.
        """
        for genome, fitness in results:
            features = self._extract_features(genome)
            self._train_features.append(features)
            self._train_targets.append(fitness)
        self._retrain()

    def predict(self, genome: Genome) -> Optional[float]:
        """Predict fitness for a genome.

        Args:
            genome: The genome to predict.

        Returns:
            Predicted fitness or None if model is not ready.
        """
        if self._model is None or len(self._train_targets) < self.min_train_samples:
            return None

        features = self._extract_features(genome).reshape(1, -1)
        try:
            pred = self._model.predict(features)[0]
            return float(pred)
        except Exception as e:
            logger.debug(f"Prediction failed: {e}")
            return None

    def evaluate(self, genome: Genome) -> EvaluationResult:
        """Evaluate a genome using the surrogate model.

        If the model is not trained enough, returns a neutral fitness.

        Args:
            genome: The genome to evaluate.

        Returns:
            EvaluationResult with predicted fitness.
        """
        pred = self.predict(genome)
        if pred is not None:
            return EvaluationResult(
                fitness=pred,
                metrics={"predicted": 1.0},
                valid=True,
            )
        return EvaluationResult(
            fitness=0.0,
            metrics={"predicted": 0.0},
            valid=False,
        )

    def is_ready(self) -> bool:
        """Check if the surrogate model is ready for predictions.

        Returns:
            True if the model has enough training data.
        """
        return len(self._train_targets) >= self.min_train_samples and self._model is not None

    def _extract_features(self, genome: Genome) -> np.ndarray:
        """Extract numerical features from a genome for the surrogate model.

        Returns:
            Feature vector: [n_layers, n_skip, n_params, avg_features, type_entropy].
        """
        n_layers = len(genome.layers)
        n_skip = len(genome.skip_connections)
        n_params = genome.compute_num_params()

        # Average hidden size
        sizes = []
        for layer in genome.layers:
            for k in ("out_features", "out_channels", "d_model"):
                if k in layer.params:
                    sizes.append(float(layer.params[k]))
        avg_size = float(np.mean(sizes)) if sizes else 0.0

        # Operation type diversity (entropy-like)
        type_counts: Dict[str, int] = {}
        for layer in genome.layers:
            type_counts[layer.op_type] = type_counts.get(layer.op_type, 0) + 1
        total = len(genome.layers)
        entropy = 0.0
        if total > 0:
            for count in type_counts.values():
                p = count / total
                entropy -= p * np.log(p + 1e-10)

        return np.array([
            float(n_layers),
            float(n_skip),
            float(n_params),
            avg_size,
            entropy,
        ], dtype=np.float32)

    def _retrain(self) -> None:
        """Retrain the surrogate model on all available data."""
        if len(self._train_targets) < self.min_train_samples:
            return

        try:
            from sklearn.ensemble import RandomForestRegressor

            X = np.array(self._train_features)
            y = np.array(self._train_targets)

            self._model = RandomForestRegressor(
                n_estimators=50,
                max_depth=5,
                random_state=42,
                n_jobs=1,
            )
            self._model.fit(X, y)
        except ImportError:
            logger.debug("sklearn not available, using simple average predictor")
            self._model = _SimpleAveragePredictor(self._train_targets)
        except Exception as e:
            logger.warning(f"Failed to train surrogate model: {e}")
            self._model = _SimpleAveragePredictor(self._train_targets)


class _SimpleAveragePredictor:
    """Fallback predictor when sklearn is not available."""

    def __init__(self, targets: List[float]) -> None:
        self.mean = float(np.mean(targets)) if targets else 0.0
        self.std = float(np.std(targets)) if len(targets) > 1 else 0.1

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using mean value with noise."""
        return np.full(X.shape[0], self.mean)
