"""MNIST classification benchmark for NAS evaluation.

Provides a standardized, fast-to-evaluate benchmark for NAS algorithms
using the MNIST digit classification dataset.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from evo_nas.core.genome import Genome
from evo_nas.evaluate.base import BaseEvaluator, EvaluationResult
from evo_nas.architectures import build_mlp, build_cnn

logger = logging.getLogger(__name__)


class MNISTBenchmark(BaseEvaluator):
    """MNIST classification benchmark.

    Builds a model from the genome, trains briefly on MNIST,
    and returns validation accuracy as fitness.

    Configurable for speed vs accuracy trade-off.
    """

    def __init__(
        self,
        architecture_type: str = "mlp",
        train_epochs: int = 3,
        batch_size: int = 128,
        learning_rate: float = 0.001,
        hidden_size: int = 128,
        validation_split: float = 0.1,
        early_stopping_patience: int = 3,
        device: str = "cpu",
        data_root: str = "./data",
        verbose: bool = False,
    ) -> None:
        """Initialize MNIST benchmark.

        Args:
            architecture_type: Type of architecture ('mlp' or 'cnn').
            train_epochs: Number of training epochs.
            batch_size: Batch size.
            learning_rate: Learning rate.
            hidden_size: Default hidden size for fixed-topology models.
            validation_split: Fraction of training data for validation.
            early_stopping_patience: Patience for early stopping.
            device: Device for computation.
            data_root: Root directory for MNIST data.
            verbose: Whether to print progress.
        """
        self.architecture_type = architecture_type
        self.train_epochs = train_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        self.validation_split = validation_split
        self.early_stopping_patience = early_stopping_patience
        self.device = torch.device(device)
        self.data_root = data_root
        self.verbose = verbose

        # Load data
        self._load_data()

    def _load_data(self) -> None:
        """Load MNIST dataset."""
        try:
            from torchvision import datasets, transforms

            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ])

            full_train = datasets.MNIST(
                root=self.data_root, train=True, download=True, transform=transform
            )
            self.test_dataset = datasets.MNIST(
                root=self.data_root, train=False, download=True, transform=transform
            )

            # Split training into train/val
            val_size = int(len(full_train) * self.validation_split)
            train_size = len(full_train) - val_size
            self.train_dataset, self.val_dataset = random_split(
                full_train, [train_size, val_size],
                generator=torch.Generator().manual_seed(42),
            )

            self.train_loader = DataLoader(
                self.train_dataset, batch_size=self.batch_size, shuffle=True
            )
            self.val_loader = DataLoader(
                self.val_dataset, batch_size=self.batch_size
            )
            self.test_loader = DataLoader(
                self.test_dataset, batch_size=self.batch_size
            )

            self.input_shape = (1, 28, 28)
            self.num_classes = 10

            logger.info(f"MNIST data loaded: {len(self.train_dataset)} train, "
                       f"{len(self.val_dataset)} val, {len(self.test_dataset)} test")

        except ImportError:
            logger.warning("torchvision not available, using synthetic MNIST-like data")
            self._load_synthetic_data()

    def _load_synthetic_data(self) -> None:
        """Load synthetic data when torchvision is unavailable."""
        n_train = 1000
        n_val = 200
        n_test = 200

        x = torch.randn(n_train + n_val + n_test, 1, 28, 28)
        y = torch.randint(0, 10, (n_train + n_val + n_test,))

        self.train_dataset = TensorDataset(x[:n_train], y[:n_train])
        self.val_dataset = TensorDataset(x[n_train:n_train + n_val], y[n_train:n_train + n_val])
        self.test_dataset = TensorDataset(x[n_train + n_val:], y[n_train + n_val:])

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=self.batch_size
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=self.batch_size
        )

        self.input_shape = (1, 28, 28)
        self.num_classes = 10
        logger.info(f"Synthetic MNIST data loaded: {n_train} train, {n_val} val, {n_test} test")

    def evaluate(self, genome: Genome) -> EvaluationResult:
        """Train and evaluate a model from the genome on MNIST.

        Args:
            genome: The genome to evaluate.

        Returns:
            EvaluationResult with validation accuracy.
        """
        try:
            model = self._build_model(genome)
            model.to(self.device)
        except Exception as e:
            logger.warning(f"Failed to build model: {e}")
            return EvaluationResult(
                fitness=0.0,
                metrics={"params": float(genome.compute_num_params())},
                valid=False,
                error=str(e),
            )

        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        patience_counter = 0
        n_params = sum(p.numel() for p in model.parameters())

        for epoch in range(self.train_epochs):
            model.train()
            train_loss = 0.0
            for x_batch, y_batch in self.train_loader:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            # Validation
            model.eval()
            correct = 0
            total = 0
            val_loss = 0.0
            with torch.no_grad():
                for x_batch, y_batch in self.val_loader:
                    x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                    outputs = model(x_batch)
                    loss = criterion(outputs, y_batch)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    total += y_batch.size(0)
                    correct += (predicted == y_batch).sum().item()

            val_acc = correct / total if total > 0 else 0.0

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
            else:
                patience_counter += 1

            if self.verbose and epoch % 2 == 0:
                logger.info(
                    f"Epoch {epoch + 1}/{self.train_epochs} - "
                    f"Train loss: {train_loss / len(self.train_loader):.4f}, "
                    f"Val acc: {val_acc:.4f}"
                )

            if (self.early_stopping_patience > 0
                    and patience_counter >= self.early_stopping_patience):
                if self.verbose:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                break

        # Test evaluation
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for x_batch, y_batch in self.test_loader:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                outputs = model(x_batch)
                _, predicted = torch.max(outputs, 1)
                test_total += y_batch.size(0)
                test_correct += (predicted == y_batch).sum().item()
        test_acc = test_correct / test_total if test_total > 0 else 0.0

        return EvaluationResult(
            fitness=float(best_val_acc),
            metrics={
                "params": float(n_params),
                "val_acc": float(best_val_acc),
                "test_acc": float(test_acc),
                "val_loss": float(val_loss / max(1, len(self.val_loader))),
                "train_loss": float(train_loss / max(1, len(self.train_loader))),
            },
            valid=True,
        )

    def _build_model(self, genome: Genome) -> nn.Module:
        """Build PyTorch model from genome."""
        if self.architecture_type == "mlp":
            input_dim = int(np.prod(self.input_shape))
            return build_mlp(genome, input_dim, self.num_classes)
        elif self.architecture_type == "cnn":
            return build_cnn(genome, self.input_shape, self.num_classes)
        else:
            raise ValueError(f"Unknown architecture type: {self.architecture_type}")

    def evaluate_batch(self, genomes: List[Genome]) -> List[EvaluationResult]:
        """Evaluate a batch of genomes sequentially.

        Args:
            genomes: List of genomes.

        Returns:
            List of evaluation results.
        """
        return [self.evaluate(g) for g in genomes]
