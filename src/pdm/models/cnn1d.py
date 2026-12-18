"""A small 1D convolutional network that learns from raw windows."""

from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn


def normalise(windows: np.ndarray) -> np.ndarray:
    """Give each window zero mean and unit standard deviation.

    Loudness alone separates Normal from faulty in this dataset, and it depends on the machine and
    the sensor mounting. Removing it makes the network learn the shape of the vibration.
    """
    centred = windows - windows.mean(axis=-1, keepdims=True)
    return (centred / centred.std(axis=-1, keepdims=True)).astype(np.float32)


class WideKernelCNN(nn.Module):
    """Four convolution blocks, then an average over time.

    The first kernel is wide (64 samples, 5 ms) so it can act like a band-pass filter tuned to the
    ringing that impacts cause. A narrow first kernel mostly reacts to noise. Averaging over time
    means it does not matter where in the window an impact falls, and keeps the network small.
    """

    def __init__(self, n_classes: int, dropout: float = 0.3) -> None:
        """Build the layers."""
        super().__init__()

        def block(inputs: int, outputs: int, kernel: int, stride: int = 1) -> list[nn.Module]:
            return [
                nn.Conv1d(inputs, outputs, kernel, stride, padding=kernel // 2, bias=False),
                nn.BatchNorm1d(outputs),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]

        self.layers = nn.Sequential(
            *block(1, 16, kernel=64, stride=8),
            *block(16, 32, kernel=5),
            *block(32, 64, kernel=5),
            *block(64, 64, kernel=5),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Return class scores for windows of shape (batch, samples)."""
        return self.layers(windows.unsqueeze(1))


@dataclass
class History:
    """Loss per epoch while choosing the number of epochs."""

    train_loss: list[float] = field(default_factory=list)
    inner_loss: list[float] = field(default_factory=list)


class CNNClassifier:
    """Trains ``WideKernelCNN`` with a leak-free choice of training length.

    Training for too long overfits, so the number of epochs has to be chosen on held-out data. Using
    the evaluation fold for that would leak it. Instead the highest training load is set aside, the
    best epoch is found on it, and a new network is trained that long on all training loads.

    That inner load holds the same damaged bearings as the rest, so this guards against memorising
    windows, not against memorising particular faults.
    """

    def __init__(self, params: dict[str, Any], seed: int) -> None:
        """Store settings from the config file."""
        self.params = params
        self.seed = seed

    def fit(self, windows: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> Self:
        """Choose the number of epochs, then train on everything.

        Args:
            windows: Raw windows, shape (n, samples).
            labels: Class names.
            groups: Motor load of each window. The highest is set aside to choose the epoch.

        Raises:
            ValueError: If there is only one load, so nothing can be set aside.
        """
        if len(np.unique(groups)) < 2:
            raise ValueError("need at least two loads to choose the number of epochs")
        self.classes_, targets = np.unique(labels, return_inverse=True)
        inputs = normalise(windows)
        inner = groups == groups.max()

        self.history_ = History()
        self._train(
            inputs[~inner],
            targets[~inner],
            self.params["max_epochs"],
            check=(inputs[inner], targets[inner]),
        )
        self.epochs_ = int(np.argmin(self.history_.inner_loss)) + 1
        self.network_ = self._train(inputs, targets, self.epochs_)
        return self

    def _loss(self, targets: np.ndarray) -> nn.Module:
        present = np.unique(targets)
        weights = np.ones(len(self.classes_))
        weights[present] = compute_class_weight("balanced", classes=present, y=targets)
        return nn.CrossEntropyLoss(torch.tensor(weights, dtype=torch.float32))

    def _train(
        self,
        inputs: np.ndarray,
        targets: np.ndarray,
        epochs: int,
        check: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> nn.Module:
        """Train a new network; with ``check``, record losses and stop once it stops improving."""
        torch.manual_seed(self.seed)
        order = torch.Generator().manual_seed(self.seed)
        network = WideKernelCNN(len(self.classes_), self.params["dropout"])
        optimiser = torch.optim.AdamW(
            network.parameters(),
            lr=self.params["learning_rate"],
            weight_decay=self.params["weight_decay"],
        )
        loss_fn = self._loss(targets)
        x, y = torch.from_numpy(inputs), torch.from_numpy(targets)
        for _ in range(epochs):
            network.train()
            total = 0.0
            for batch in torch.randperm(len(x), generator=order).split(self.params["batch_size"]):
                if len(batch) < 2:  # batch normalisation needs at least two windows
                    continue
                optimiser.zero_grad()
                loss = loss_fn(network(x[batch]), y[batch])
                loss.backward()
                optimiser.step()
                total += loss.item() * len(batch)
            if check is not None:
                self.history_.train_loss.append(total / len(x))
                scores = self._scores(network, check[0])
                inner_loss = self._loss(check[1])(scores, torch.from_numpy(check[1])).item()
                self.history_.inner_loss.append(inner_loss)
                since_best = len(self.history_.inner_loss) - 1 - np.argmin(self.history_.inner_loss)
                if since_best >= self.params["patience"]:
                    break
        return network.eval()

    @staticmethod
    def _scores(network: nn.Module, inputs: np.ndarray) -> torch.Tensor:
        network.eval()
        with torch.no_grad():
            return torch.cat([network(part) for part in torch.from_numpy(inputs).split(512)])

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        """Class probabilities, in the order of ``classes_``."""
        return torch.softmax(self._scores(self.network_, normalise(windows)), dim=1).numpy()

    def predict(self, windows: np.ndarray) -> np.ndarray:
        """Most likely class."""
        return self.classes_[self.predict_proba(windows).argmax(axis=1)]
