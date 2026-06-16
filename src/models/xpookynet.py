"""
XpookyNet — Core CNN Architecture
===================================

Exact reproduction of the XpookyNet architecture described in:

    Kookani et al., "XpookyNet: Advancement in Quantum System Analysis
    through Convolutional Neural Networks for Detection of Entanglement",
    2024.

**Why CNNs work on density matrices**

A density matrix ρ of a composite quantum system is a d×d Hermitian,
positive-semidefinite matrix whose structure directly encodes the
correlations between subsystems:

  • **Separable states** — ρ can be written as a convex combination of
    product states.  The resulting matrix tends to have *block-diagonal*
    or *sparse off-diagonal* patterns that reflect the statistical
    independence of the subsystems.

  • **Entangled states** — ρ exhibits *dense, structured off-diagonal*
    elements whose magnitude and phase encode non-classical correlations.
    These patterns look qualitatively different from separable ones.

When ρ is cast into a (d, d, 2) real tensor (real and imaginary
channels), it becomes an "image" where each pixel is a matrix element.
Convolutional kernels naturally capture the **local spatial patterns**
in this image:

  1. Small 3×3 filters detect local phase and magnitude structures.
  2. Pooling layers aggregate these micro-features into coarser
     representations.
  3. The fully-connected head maps the aggregated features to class
     probabilities (entangled vs. separable) or continuous EoF.

This approach sidesteps the need for hand-crafted entanglement witnesses
or expensive partial-trace computations, learning directly from data.

Architecture summary (binary classifier)
-----------------------------------------
::

    Input (d, d, 2)
    → Conv2D(16, 3×3, same) → LeakyReLU(0.01) → MaxPool2D(2×2)
    → Conv2D(32, 3×3, same) → LeakyReLU(0.01) → MaxPool2D(2×2)
    → Flatten → Dense(num_classes, softmax)

Optimizer: SGD(lr=1e-3, momentum=0.9)
Loss:      binary_crossentropy (2-class) / categorical_crossentropy (multi)
"""

from __future__ import annotations

import sys
from typing import Optional, Tuple

import tensorflow as tf
from tensorflow.keras import Model, layers, optimizers

# ── project config ──────────────────────────────────────────────────────────
sys.path.insert(0, "/Users/vartikasrivastava/Documents/xpookynet")
from configs.config import (  # noqa: E402
    LEARNING_RATE,
    MIN_LR,
    MOMENTUM,
    XPOOKY_CONV_FILTERS,
    XPOOKY_KERNEL_SIZE,
    XPOOKY_LEAKY_ALPHA,
    XPOOKY_PADDING,
    XPOOKY_POOL_SIZE,
    XPOOKY_POOL_STRIDE,
)


# ────────────────────────────────────────────────────────────────────────────
# Builder helpers
# ────────────────────────────────────────────────────────────────────────────
def _conv_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: Tuple[int, int],
    padding: str,
    alpha: float,
    pool_size: Tuple[int, int],
    pool_stride: int,
    name_prefix: str,
) -> tf.Tensor:
    """Single Conv → LeakyReLU → MaxPool block.

    This is the fundamental building block of XpookyNet.  Each block
    applies a 2-D convolution to extract spatial features, a LeakyReLU
    activation to introduce non-linearity while avoiding dead neurons,
    and max-pooling to down-sample and add translational invariance.
    """
    x = layers.Conv2D(
        filters,
        kernel_size,
        padding=padding,
        name=f"{name_prefix}_conv",
    )(x)
    x = layers.LeakyReLU(alpha=alpha, name=f"{name_prefix}_lrelu")(x)
    x = layers.MaxPool2D(
        pool_size=pool_size,
        strides=pool_stride,
        padding="valid",
        name=f"{name_prefix}_pool",
    )(x)
    return x


# ────────────────────────────────────────────────────────────────────────────
# Classifier
# ────────────────────────────────────────────────────────────────────────────
def build_xpookynet_classifier(
    input_shape: Tuple[int, int, int],
    num_classes: int = 2,
) -> Model:
    """Build the XpookyNet classification model.

    Architecture exactly matches the paper specification:

    * Two convolutional blocks (16 → 32 filters).
    * ``same`` padding so spatial dimensions are preserved before
      pooling.
    * ``LeakyReLU(α=0.01)`` avoids the dying-ReLU problem common in
      small networks with aggressive pooling.
    * A single Dense head with softmax produces class probabilities.

    For the **2-qubit binary** task, ``input_shape = (4, 4, 2)`` and
    ``num_classes = 2``.  For the **3-qubit multi-class** task,
    ``input_shape = (8, 8, 2)`` and ``num_classes = 5``.

    Parameters
    ----------
    input_shape : tuple of int
        Shape of a single input tensor, e.g. ``(4, 4, 2)``.
    num_classes : int
        Number of output classes (2 for binary, 5 for 3-qubit).

    Returns
    -------
    tf.keras.Model
        Uncompiled Keras model.
    """
    inp = layers.Input(shape=input_shape, name="density_matrix_input")

    x = inp
    for i, n_filters in enumerate(XPOOKY_CONV_FILTERS):
        x = _conv_block(
            x,
            filters=n_filters,
            kernel_size=XPOOKY_KERNEL_SIZE,
            padding=XPOOKY_PADDING,
            alpha=XPOOKY_LEAKY_ALPHA,
            pool_size=XPOOKY_POOL_SIZE,
            pool_stride=XPOOKY_POOL_STRIDE,
            name_prefix=f"block{i + 1}",
        )

    x = layers.Flatten(name="flatten")(x)
    out = layers.Dense(num_classes, activation="softmax", name="classifier")(x)

    model = Model(inputs=inp, outputs=out, name="XpookyNet_Classifier")
    return model


# ────────────────────────────────────────────────────────────────────────────
# Regressor
# ────────────────────────────────────────────────────────────────────────────
def build_xpookynet_regressor(
    input_shape: Tuple[int, int, int],
) -> Model:
    """Build the XpookyNet regression model for EoF prediction.

    Same convolutional backbone as the classifier, but the head is:

    ::

        Flatten → Dense(32, LeakyReLU) → Dense(1, sigmoid)

    * The intermediate Dense(32) provides a non-linear mapping from
      spatial features to the continuous EoF value.
    * **Sigmoid** is used because EoF ∈ [0, 1], and sigmoid naturally
      constrains the output to this range.
    * The loss is **MSE** (mean squared error) and the tracked metric
      is **MAE** (mean absolute error).

    Parameters
    ----------
    input_shape : tuple of int
        E.g. ``(4, 4, 2)`` for 2-qubit states.

    Returns
    -------
    tf.keras.Model
        Uncompiled Keras model.
    """
    inp = layers.Input(shape=input_shape, name="density_matrix_input")

    x = inp
    for i, n_filters in enumerate(XPOOKY_CONV_FILTERS):
        x = _conv_block(
            x,
            filters=n_filters,
            kernel_size=XPOOKY_KERNEL_SIZE,
            padding=XPOOKY_PADDING,
            alpha=XPOOKY_LEAKY_ALPHA,
            pool_size=XPOOKY_POOL_SIZE,
            pool_stride=XPOOKY_POOL_STRIDE,
            name_prefix=f"block{i + 1}",
        )

    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(32, name="regression_hidden")(x)
    x = layers.LeakyReLU(alpha=XPOOKY_LEAKY_ALPHA, name="regression_lrelu")(x)
    out = layers.Dense(1, activation="sigmoid", name="eof_output")(x)

    model = Model(inputs=inp, outputs=out, name="XpookyNet_Regressor")
    return model


# ────────────────────────────────────────────────────────────────────────────
# Compilation helpers
# ────────────────────────────────────────────────────────────────────────────
def compile_classifier(
    model: Model,
    num_classes: int = 2,
    learning_rate: float = LEARNING_RATE,
    momentum: float = MOMENTUM,
) -> Model:
    """Compile a classification model with the paper's optimiser & loss.

    * **SGD with momentum** — the paper uses classic SGD with Nesterov-free
      momentum of 0.9.  This is a deliberate choice: for the relatively
      shallow XpookyNet architecture, adaptive optimisers (Adam) often
      generalise no better than well-tuned SGD, which also provides
      smoother convergence curves.
    * **Loss selection** — ``binary_crossentropy`` for the 2-class task
      (with ``from_logits=False`` since we already apply softmax),
      ``categorical_crossentropy`` for multi-class.

    Parameters
    ----------
    model : tf.keras.Model
        The model to compile (in-place).
    num_classes : int
        Number of target classes.
    learning_rate : float
        Initial learning rate.
    momentum : float
        SGD momentum coefficient.

    Returns
    -------
    tf.keras.Model
        The same model (now compiled).
    """
    opt = optimizers.SGD(learning_rate=learning_rate, momentum=momentum)

    if num_classes == 2:
        loss = "binary_crossentropy"
    else:
        loss = "categorical_crossentropy"

    model.compile(optimizer=opt, loss=loss, metrics=["accuracy"])
    return model


def compile_regressor(
    model: Model,
    learning_rate: float = LEARNING_RATE,
    momentum: float = MOMENTUM,
) -> Model:
    """Compile a regression model with MSE loss and MAE metric.

    Parameters
    ----------
    model : tf.keras.Model
        The model to compile (in-place).
    learning_rate : float
        Initial learning rate.
    momentum : float
        SGD momentum coefficient.

    Returns
    -------
    tf.keras.Model
        The same model (now compiled).
    """
    opt = optimizers.SGD(learning_rate=learning_rate, momentum=momentum)
    model.compile(optimizer=opt, loss="mse", metrics=["mae"])
    return model
