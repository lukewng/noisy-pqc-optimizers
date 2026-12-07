"""Iris data, amplitude encoding and seeded stratified splits."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris

# Per-feature maxima used by the original example to rescale the features.
FEATURE_SCALE = np.array([7.9, 4.4, 6.9, 2.5])

TASKS = {
    # name: (classes used, label vector for each class)
    "iris3": ((0, 1, 2), {0: [1, 1], 1: [1, -1], 2: [-1, 1]}),
    # The two overlapping species: the hard part of Iris.
    "versicolor_virginica": ((1, 2), {1: [1], 2: [-1]}),
}


def encode(features: np.ndarray, nqubits: int) -> np.ndarray:
    """Amplitude encoding of the original example: rescale, square, pad, normalise."""
    x = (features / FEATURE_SCALE) ** 2
    x = np.pad(x, ((0, 0), (0, 2 ** nqubits - x.shape[1])))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def load_task(task: str, nqubits: int, seed: int, n_train_per_class=35):
    """Seeded stratified train/test split.

    Each class contributes ``n_train_per_class`` training samples (35 of 50, as
    in the original 105/45 split). The rest go to the test set. Each seed
    gives a different shuffle, so results average over sampling as well as
    initialisation.

    Returns dict with encoded kets, raw features and +-1 labels per measured qubit.
    """
    classes, label_map = TASKS[task]
    iris = load_iris()
    X, y = iris.data, iris.target
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in classes:
        idx = rng.permutation(np.flatnonzero(y == c))
        train_idx += list(idx[:n_train_per_class])
        test_idx += list(idx[n_train_per_class:])
    train_idx = rng.permutation(train_idx)
    test_idx = rng.permutation(test_idx)

    def pack(idx):
        return {
            "kets": encode(X[idx], nqubits),
            "features": X[idx],
            "y": y[idx],
            "labels": np.array([label_map[c] for c in y[idx]], dtype=float),
        }

    return {"train": pack(train_idx), "test": pack(test_idx),
            "nclasses": len(classes)}
