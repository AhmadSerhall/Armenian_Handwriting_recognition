# Ahmad Serhal and Melissa Karakouzian
"""Reusable PyTorch training loop for Aybloom CNN experiments."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    """Loss and accuracy observed during one complete epoch."""

    loss: float
    accuracy: float


@dataclass(slots=True)
class TrainingHistory:
    """Metrics collected while training a CNN."""

    train: list[EpochMetrics]
    validation: list[EpochMetrics]
    best_validation_accuracy: float = -1.0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible training-curve representation."""
        return {
            "train": [asdict(metrics) for metrics in self.train],
            "validation": [asdict(metrics) for metrics in self.validation],
            "best_validation_accuracy": self.best_validation_accuracy,
        }


class ModelTrainer:
    """Train a torch classification model and retain its best validation state."""

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 0.001,
        device: torch.device | str | None = None,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.loss_function = nn.CrossEntropyLoss()

    def train(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        epochs: int,
        checkpoint_path: Path | str | None = None,
    ) -> TrainingHistory:
        """Train for a fixed number of epochs and checkpoint the best model."""
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        history = TrainingHistory(train=[], validation=[])
        for _ in range(epochs):
            train_metrics = self._run_epoch(train_loader, training=True)
            validation_metrics = self._run_epoch(validation_loader, training=False)
            history.train.append(train_metrics)
            history.validation.append(validation_metrics)
            if validation_metrics.accuracy > history.best_validation_accuracy:
                history.best_validation_accuracy = validation_metrics.accuracy
                if checkpoint_path is not None:
                    self._save_checkpoint(checkpoint_path)
        return history

    def predict(self, loader: DataLoader) -> tuple[list[int], list[int]]:
        """Return true and predicted labels from an evaluation loader."""
        self.model.eval()
        expected_labels: list[int] = []
        predicted_labels: list[int] = []
        with torch.no_grad():
            for images, labels in loader:
                outputs = self.model(images.to(self.device))
                predictions = outputs.argmax(dim=1).cpu()
                expected_labels.extend(labels.tolist())
                predicted_labels.extend(predictions.tolist())
        return expected_labels, predicted_labels

    def _run_epoch(self, loader: DataLoader, training: bool) -> EpochMetrics:
        """Execute one training or validation epoch."""
        self.model.train(mode=training)
        total_loss = 0.0
        correct_predictions = 0
        total_examples = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                if training:
                    self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.loss_function(outputs, labels)
                if training:
                    loss.backward()
                    self.optimizer.step()
                total_loss += loss.item() * len(labels)
                correct_predictions += (outputs.argmax(dim=1) == labels).sum().item()
                total_examples += len(labels)
        if total_examples == 0:
            raise ValueError("DataLoader did not yield any examples.")
        return EpochMetrics(
            loss=total_loss / total_examples,
            accuracy=correct_predictions / total_examples,
        )

    def _save_checkpoint(self, checkpoint_path: Path | str) -> None:
        """Save model weights for the current best validation epoch."""
        destination = Path(checkpoint_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), destination)


def save_training_curves(
    history: TrainingHistory,
    output_path: Path | str,
) -> None:
    """Save train/validation loss and accuracy charts."""
    import matplotlib.pyplot as plt

    epochs: Sequence[int] = range(1, len(history.train) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [item.loss for item in history.train], label="Train")
    axes[0].plot(
        epochs,
        [item.loss for item in history.validation],
        label="Validation",
    )
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[0].legend()
    axes[1].plot(epochs, [item.accuracy for item in history.train], label="Train")
    axes[1].plot(
        epochs,
        [item.accuracy for item in history.validation],
        label="Validation",
    )
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
