"""
Dataset Construction & Management
==================================

End-to-end utilities for turning raw density matrices and labels into
train / validation / test splits stored as ``.npz`` archives, and for
building optimised ``tf.data.Dataset`` pipelines that feed the XpookyNet
training loop.

Design decisions
----------------
* **Stratified splitting** — quantum datasets are often class-imbalanced
  (e.g., 5 entanglement classes with varying generation rates).  We use
  ``sklearn.model_selection.train_test_split`` with ``stratify`` to
  ensure every split mirrors the overall class distribution.

* **tf.data with prefetch** — for datasets of 10⁵–10⁶ samples, the
  ``tf.data`` pipeline with ``AUTOTUNE`` prefetch keeps the GPU
  saturated while the CPU prepares the next batch.

* **.npz persistence** — NumPy's compressed archive format is compact,
  fast, and does not require any serialisation framework beyond NumPy
  itself.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# ── project imports ─────────────────────────────────────────────────────────
sys.path.insert(0, "/Users/vartikasrivastava/Documents/xpookynet")
from configs.config import (  # noqa: E402
    BATCH_SIZE,
    DATA_DIR,
    RANDOM_SEED,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
)
from src.data.tensor_conversion import batch_convert  # noqa: E402


# ────────────────────────────────────────────────────────────────────────────
# Dataset creation
# ────────────────────────────────────────────────────────────────────────────
def create_dataset(
    density_matrices: np.ndarray,
    labels: np.ndarray,
    eof_values: Optional[np.ndarray] = None,
    train_ratio: float = TRAIN_SPLIT,
    val_ratio: float = VAL_SPLIT,
    test_ratio: float = TEST_SPLIT,
    random_seed: int = RANDOM_SEED,
) -> Dict[str, np.ndarray]:
    """Build train / val / test splits from raw density matrices.

    Steps
    -----
    1. Convert complex ``(N, d, d)`` density matrices to real-valued
       ``(N, d, d, 2)`` tensors via :func:`batch_convert`.
    2. Perform **stratified** splitting so that every split preserves the
       original class distribution.
    3. Optionally propagate Entanglement of Formation (EoF) values
       through the same splits for the regression task.

    Parameters
    ----------
    density_matrices : np.ndarray
        Complex array of shape ``(N, d, d)``.
    labels : np.ndarray
        Integer class labels of shape ``(N,)`` or one-hot ``(N, C)``.
    eof_values : np.ndarray, optional
        Continuous EoF values of shape ``(N,)`` for the regression task.
    train_ratio, val_ratio, test_ratio : float
        Fractional sizes of splits.  Must sum to 1.0 (±1e-6).
    random_seed : int
        Seed for reproducible splits.

    Returns
    -------
    dict
        Keys: ``X_train``, ``X_val``, ``X_test``,
              ``y_train``, ``y_val``, ``y_test``,
              and optionally ``eof_train``, ``eof_val``, ``eof_test``.

    Raises
    ------
    ValueError
        If split ratios do not approximately sum to 1.
    """
    # ── validate split ratios ───────────────────────────────────────────
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total:.6f}."
        )

    # ── convert density matrices to CNN tensors ─────────────────────────
    X: np.ndarray = batch_convert(density_matrices)

    # ── determine stratification labels ─────────────────────────────────
    if labels.ndim == 2:
        # one-hot → integer for stratification
        stratify_labels = np.argmax(labels, axis=1)
    else:
        stratify_labels = labels

    # ── first split: train vs. (val + test) ─────────────────────────────
    val_test_ratio = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X,
        labels,
        np.arange(len(labels)),
        test_size=val_test_ratio,
        random_state=random_seed,
        stratify=stratify_labels,
    )

    # ── second split: val vs. test ──────────────────────────────────────
    relative_test_ratio = test_ratio / val_test_ratio
    stratify_temp = (
        np.argmax(y_temp, axis=1) if y_temp.ndim == 2 else y_temp
    )
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp,
        y_temp,
        idx_temp,
        test_size=relative_test_ratio,
        random_state=random_seed,
        stratify=stratify_temp,
    )

    dataset: Dict[str, np.ndarray] = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }

    # ── propagate EoF values through the same index splits ──────────────
    if eof_values is not None:
        eof_values = np.asarray(eof_values, dtype=np.float64)
        dataset["eof_train"] = eof_values[idx_train]
        dataset["eof_val"] = eof_values[idx_val]
        dataset["eof_test"] = eof_values[idx_test]

    return dataset


# ────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ────────────────────────────────────────────────────────────────────────────
def save_dataset(dataset: Dict[str, np.ndarray], filepath: str) -> None:
    """Save a dataset dictionary to a compressed ``.npz`` archive.

    Parameters
    ----------
    dataset : dict
        Dictionary produced by :func:`create_dataset`.
    filepath : str
        Destination path.  A ``.npz`` extension is appended automatically
        by NumPy if not already present.
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    np.savez_compressed(filepath, **dataset)
    print(f"[dataset] Saved to {filepath}")


def load_dataset(filepath: str) -> Dict[str, np.ndarray]:
    """Load a dataset dictionary from a ``.npz`` archive.

    Parameters
    ----------
    filepath : str
        Path to a ``.npz`` file created by :func:`save_dataset`.

    Returns
    -------
    dict
        Dictionary with the same keys stored by :func:`save_dataset`.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    data = np.load(filepath, allow_pickle=False)
    dataset: Dict[str, np.ndarray] = {key: data[key] for key in data.files}
    print(f"[dataset] Loaded from {filepath}  — keys: {list(dataset.keys())}")
    return dataset


# ────────────────────────────────────────────────────────────────────────────
# tf.data pipeline
# ────────────────────────────────────────────────────────────────────────────
def make_tf_dataset(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = True,
    buffer_size: int = 10_000,
) -> tf.data.Dataset:
    """Create an optimised ``tf.data.Dataset`` pipeline.

    Using ``tf.data`` instead of feeding raw NumPy arrays to
    ``model.fit()`` gives two key advantages:

    1. **Overlap I/O and compute** — ``prefetch(AUTOTUNE)`` lets TF
       prepare the next batch on the CPU while the current batch is
       training on the GPU.
    2. **Consistent shuffling** — per-epoch shuffling with a large
       buffer prevents the model from memorising sample order.

    Parameters
    ----------
    X : np.ndarray
        Feature tensors of shape ``(N, d, d, 2)``.
    y : np.ndarray
        Labels — integer, one-hot, or continuous.
    batch_size : int
        Mini-batch size.
    shuffle : bool
        Whether to shuffle before batching (disable for test sets).
    buffer_size : int
        Shuffle-buffer size.  Should be ≥ dataset size for perfect
        uniformity, but 10 k is a practical default.

    Returns
    -------
    tf.data.Dataset
        Batched, optionally shuffled, and prefetched dataset.
    """
    ds = tf.data.Dataset.from_tensor_slices((X, y))

    if shuffle:
        ds = ds.shuffle(buffer_size=buffer_size, seed=RANDOM_SEED)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    return ds
