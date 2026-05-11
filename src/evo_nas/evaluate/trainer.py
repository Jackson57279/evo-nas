"""Training-based evaluator that builds and trains PyTorch models."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from evo_nas.evaluate.base import BaseEvaluator, EvaluationResult
from evo_nas.core.genome import Genome
from evo_nas.architectures import build_mlp, build_cnn, build_transformer

logger = logging.getLogger(__name__)


class TrainingEvaluator(BaseEvaluator):
    """Evaluator that builds a PyTorch model from a genome,
    trains it for a small number of epochs, and returns validation accuracy.

    Attributes:
        search_space_type: Type of search space ('mlp', 'cnn', 'transformer').
        input_shape: Input data shape.
        num_classes: Number of output classes.
        train_epochs: Number of training epochs.
        batch_size: Batch size for training.
        learning_rate: Learning rate.
        early_stopping_patience: Patience for early stopping (0 = disabled).
        validation_split: Fraction of data for validation.
        device: Device to use ('cpu' or 'cuda').
        verbose: Whether to print training progress.
    """

    def __init__(
        self,
        search_space_type: str = "mlp",
        input_shape: Tuple[int, ...] = (1, 28, 28),
        num_classes: int = 10,
        train_epochs: int = 5,
        batch_size: int = 64,
        learning_rate: float = 0.001,
        early_stopping_patience: int = 3,
        validation_split: float = 0.2,
        device: str = "cpu",
        verbose: bool = False,
    ) -> None:
        self.search_space_type = search_space_type
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.train_epochs = train_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.early_stopping_patience = early_stopping_patience
        self.validation_split = validation_split
        self.device = torch.device(device)
        self.verbose = verbose

    def evaluate(self, genome: Genome) -> EvaluationResult:
        """Build, train, and evaluate a model from the genome.

        Args:
            genome: The genome to evaluate.

        Returns:
            EvaluationResult with validation accuracy as fitness.
        """
        start_time = time.time()

        try:
            model = self._build_model(genome)
            model.to(self.device)
        except Exception as e:
            logger.warning(f"Failed to build model from genome: {e}")
            return EvaluationResult(
                fitness=-1.0,
                metrics={"params": float(genome.compute_num_params())},
                valid=False,
                error=str(e),
            )

        # Create synthetic data for evaluation
        # In practice, this data should be set via set_data()
        x_train = torch.randn(256, *self.input_shape)
        y_train = torch.randint(0, self.num_classes, (256,))
        x_val = torch.randn(64, *self.input_shape)
        y_val = torch.randint(0, self.num_classes, (64,))

        train_dataset = TensorDataset(x_train, y_train)
        val_dataset = TensorDataset(x_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        patience_counter = 0
        n_params = sum(p.numel() for p in model.parameters())

        for epoch in range(self.train_epochs):
            model.train()
            train_loss = 0.0
            for x_batch, y_batch in train_loader:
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
                for x_batch, y_batch in val_loader:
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
                    f"Train loss: {train_loss / len(train_loader):.4f}, "
                    f"Val acc: {val_acc:.4f}"
                )

            # Early stopping
            if (self.early_stopping_patience > 0
                    and patience_counter >= self.early_stopping_patience):
                if self.verbose:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                break

        elapsed = time.time() - start_time

        return EvaluationResult(
            fitness=float(best_val_acc),
            metrics={
                "params": float(n_params),
                "val_loss": float(val_loss / len(val_loader)),
                "train_time": elapsed,
                "epochs_completed": epoch + 1,
            },
            valid=True,
        )

    def _build_model(self, genome: Genome) -> nn.Module:
        """Build a PyTorch model from the genome."""
        if self.search_space_type == "mlp":
            input_dim = int(np.prod(self.input_shape))
            return build_mlp(genome, input_dim, self.num_classes)
        elif self.search_space_type == "cnn":
            return build_cnn(genome, self.input_shape, self.num_classes)
        elif self.search_space_type == "transformer":
            return build_transformer(genome, input_dim=self.input_shape[0], num_classes=self.num_classes)
        else:
            raise ValueError(f"Unknown search space type: {self.search_space_type}")
