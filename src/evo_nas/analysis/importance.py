"""Architecture parameter importance analysis.

Identifies which architectural parameters most strongly influence
performance using sensitivity analysis and feature importance.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome

logger = logging.getLogger(__name__)


class ImportanceAnalyzer:
    """Analyzes the importance of architectural parameters.

    Uses a random forest model (or simple correlation analysis)
    to determine which genome parameters most influence fitness.
    """

    def __init__(self) -> None:
        """Initialize importance analyzer."""
        self._feature_names: List[str] = []
        self._importances: Optional[np.ndarray] = None
        self._model: Any = None

    def analyze(
        self,
        genomes: List[Genome],
        method: str = "random_forest",
    ) -> Dict[str, float]:
        """Compute parameter importance from evaluated genomes.

        Args:
            genomes: List of evaluated genomes with fitness values.
            method: Importance method ('random_forest', 'correlation').

        Returns:
            Dict mapping parameter names to importance scores.
        """
        evaluated = [(g, g.fitness) for g in genomes if g.fitness is not None]
        if len(evaluated) < 5:
            logger.warning("Too few evaluated genomes for importance analysis")
            return {}

        features, feature_names = self._extract_features([g for g, _ in evaluated])
        targets = np.array([f for _, f in evaluated])

        if method == "random_forest":
            return self._rf_importance(features, feature_names, targets)
        elif method == "correlation":
            return self._correlation_importance(features, feature_names, targets)
        else:
            raise ValueError(f"Unknown importance method: {method}")

    def _extract_features(
        self, genomes: List[Genome]
    ) -> Tuple[np.ndarray, List[str]]:
        """Extract interpretable features from genomes.

        Args:
            genomes: List of genomes.

        Returns:
            (feature_matrix, feature_names) tuple.
        """
        feature_list = []
        for g in genomes:
            features: Dict[str, float] = {}
            features["n_layers"] = float(len(g.layers))
            features["n_skip"] = float(len(g.skip_connections))
            features["n_params"] = float(g.compute_num_params())

            # Per-type layer counts
            type_counts: Dict[str, int] = {}
            for layer in g.layers:
                type_counts[layer.op_type] = type_counts.get(layer.op_type, 0) + 1
            for op_type, count in type_counts.items():
                features[f"count_{op_type}"] = float(count)

            # Average hidden size
            sizes = []
            for layer in g.layers:
                for k in ("out_features", "out_channels", "d_model"):
                    if k in layer.params:
                        sizes.append(float(layer.params[k]))
            if sizes:
                features["avg_hidden_size"] = float(np.mean(sizes))
                features["max_hidden_size"] = float(np.max(sizes))

            # Dropout stats
            dropouts = [
                layer.params.get("p", 0.0) for layer in g.layers
                if layer.op_type == "dropout"
            ]
            if dropouts:
                features["avg_dropout"] = float(np.mean(dropouts))
                features["max_dropout"] = float(np.max(dropouts))

            # Activation diversity
            activations = set()
            for layer in g.layers:
                act = layer.params.get("activation")
                if act:
                    activations.add(act)
            features["n_unique_activations"] = float(len(activations))

            feature_list.append(features)

        # Build consistent feature matrix
        all_keys = sorted(set().union(*(f.keys() for f in feature_list)))
        matrix = np.zeros((len(feature_list), len(all_keys)))
        for i, features in enumerate(feature_list):
            for j, key in enumerate(all_keys):
                matrix[i, j] = features.get(key, 0.0)

        # Normalize
        matrix = (matrix - matrix.mean(axis=0)) / (matrix.std(axis=0) + 1e-10)

        self._feature_names = all_keys
        return matrix, all_keys

    def _rf_importance(
        self,
        features: np.ndarray,
        feature_names: List[str],
        targets: np.ndarray,
    ) -> Dict[str, float]:
        """Compute feature importance using random forest."""
        try:
            from sklearn.ensemble import RandomForestRegressor

            self._model = RandomForestRegressor(
                n_estimators=100, max_depth=5, random_state=42
            )
            self._model.fit(features, targets)

            self._importances = self._model.feature_importances_
            result = dict(zip(feature_names, self._importances))
            return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))

        except ImportError:
            logger.warning("sklearn not available, falling back to correlation")
            return self._correlation_importance(features, feature_names, targets)

    def _correlation_importance(
        self,
        features: np.ndarray,
        feature_names: List[str],
        targets: np.ndarray,
    ) -> Dict[str, float]:
        """Compute feature importance using correlation."""
        importances = {}
        for i, name in enumerate(feature_names):
            if np.std(features[:, i]) > 0:
                corr = float(np.abs(np.corrcoef(features[:, i], targets)[0, 1]))
                importances[name] = corr
            else:
                importances[name] = 0.0

        return dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    def get_top_features(self, n: int = 5) -> List[Tuple[str, float]]:
        """Get the top n most important features.

        Args:
            n: Number of top features to return.

        Returns:
            List of (feature_name, importance) tuples.
        """
        if self._importances is None:
            return []

        indices = np.argsort(self._importances)[::-1][:n]
        return [(self._feature_names[i], float(self._importances[i]))
                for i in indices]

    def sensitivity_analysis(
        self,
        base_genome: Genome,
        param_name: str,
        values: List[Any],
        fitness_predictor: Any,
    ) -> List[Tuple[Any, float]]:
        """Perform one-at-a-time sensitivity analysis.

        Varies a single parameter and observes the predicted fitness change.

        Args:
            base_genome: Base genome to perturb.
            param_name: Parameter name to vary.
            values: Values to try for the parameter.
            fitness_predictor: Callable that takes a genome and returns predicted fitness.

        Returns:
            List of (param_value, predicted_fitness) pairs.
        """
        import copy

        results = []
        for val in values:
            genome = copy.deepcopy(base_genome)
            # Apply the parameter change to the genome
            self._set_param(genome, param_name, val)
            pred = fitness_predictor(genome)
            results.append((val, float(pred) if pred is not None else 0.0))

        return results

    def _set_param(self, genome: Genome, param_name: str, value: Any) -> None:
        """Set a parameter on a genome (modifies in place)."""
        if param_name == "n_layers":
            while len(genome.layers) > value:
                genome.layers.pop()
            while len(genome.layers) < value:
                from evo_nas.core.genome import LayerConfig
                genome.layers.append(LayerConfig("linear", {
                    "out_features": 128,
                    "activation": "relu",
                }))
        elif param_name == "n_skip":
            while len(genome.skip_connections) > value:
                genome.skip_connections.pop()
        else:
            # Try to set on individual layers
            for layer in genome.layers:
                if param_name in layer.params:
                    layer.params[param_name] = value

    def summary(self, genomes: List[Genome]) -> Dict[str, Any]:
        """Get a comprehensive importance analysis summary.

        Args:
            genomes: List of evaluated genomes.

        Returns:
            Dictionary with importance analysis results.
        """
        importances = self.analyze(genomes)

        return {
            "n_features": len(importances),
            "top_features": self.get_top_features(5),
            "importances": importances,
            "generated_at": __import__("time").time(),
        }
