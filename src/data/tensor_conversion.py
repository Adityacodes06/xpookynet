"""
Density Matrix ↔ Tensor Conversion
====================================

This module handles the critical interface between quantum physics and deep
learning: converting complex-valued density matrices into real-valued tensors
that convolutional neural networks can process.

**Why this representation works for CNNs:**

A density matrix ρ for an n-qubit system lives in ℂ^{d×d} (d = 2^n).  CNNs
require real-valued inputs, so we decompose ρ into its real and imaginary
parts and stack them as separate *channels*—exactly analogous to the R, G, B
channels of a colour image.

    tensor[:, :, 0] = Re(ρ)
    tensor[:, :, 1] = Im(ρ)

This channel decomposition is lossless (Re + i·Im recovers ρ exactly) and
preserves the *spatial* correlations between matrix elements that encode
inter-qubit entanglement structure.  Convolutional kernels sliding over this
(d, d, 2) "image" learn local patterns in the matrix—off-diagonal magnitude
clusters, phase structures, block-diagonal separability signatures—that
correspond directly to physically meaningful entanglement features.

The (d, d, 2) layout also means the same CNN architecture scales naturally
from 2-qubit (4×4×2) to 3-qubit (8×8×2) inputs; only the spatial
dimensions change, not the channel count.

References
----------
Kookani et al., "XpookyNet: Advancement in Quantum System Analysis through
Convolutional Neural Networks for Detection of Entanglement", 2024.
"""

from __future__ import annotations

import sys
from typing import Union

import numpy as np

# ── project config ──────────────────────────────────────────────────────────
sys.path.insert(0, "/Users/vartikasrivastava/Documents/xpookynet")
from configs.config import TWO_QUBIT_DIM, THREE_QUBIT_DIM  # noqa: E402


# ────────────────────────────────────────────────────────────────────────────
# Single matrix conversion
# ────────────────────────────────────────────────────────────────────────────
def density_matrix_to_tensor(rho: np.ndarray) -> np.ndarray:
    """Convert a single complex density matrix to a real-valued CNN tensor.

    The conversion splits the complex matrix into its real and imaginary
    components and stacks them along a new trailing axis to form a
    two-channel "image".  This is the canonical representation used by
    XpookyNet and similar quantum-ML architectures because:

    1. **Lossless encoding** — Re(ρ) and Im(ρ) together fully determine ρ.
    2. **CNN-compatible** — shape (d, d, 2) mirrors standard image format
       (height, width, channels), allowing off-the-shelf convolutional
       architectures to be applied without modification.
    3. **Spatial locality** — entanglement signatures manifest as structured
       off-diagonal patterns in ρ.  Convolution kernels are designed to
       detect exactly such local spatial features.

    Parameters
    ----------
    rho : np.ndarray
        Complex density matrix of shape ``(d, d)`` where
        ``d ∈ {4, 8, ...}`` is the Hilbert-space dimension.

    Returns
    -------
    np.ndarray
        Real-valued tensor of shape ``(d, d, 2)`` with dtype ``float64``.
        Channel 0 = Re(ρ), Channel 1 = Im(ρ).

    Raises
    ------
    ValueError
        If *rho* is not a square 2-D array.

    Examples
    --------
    >>> rho = np.array([[0.5+0j, 0.5+0j], [0.5+0j, 0.5+0j]])
    >>> t = density_matrix_to_tensor(rho)
    >>> t.shape
    (2, 2, 2)
    """
    rho = np.asarray(rho)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError(
            f"Expected a square 2-D density matrix, got shape {rho.shape}."
        )

    real_part: np.ndarray = rho.real.astype(np.float64)
    imag_part: np.ndarray = rho.imag.astype(np.float64)
    return np.stack([real_part, imag_part], axis=-1)


# ────────────────────────────────────────────────────────────────────────────
# Inverse conversion
# ────────────────────────────────────────────────────────────────────────────
def tensor_to_density_matrix(tensor: np.ndarray) -> np.ndarray:
    """Reconstruct a complex density matrix from a (d, d, 2) real tensor.

    This is the exact inverse of :func:`density_matrix_to_tensor`:

        ρ = tensor[:, :, 0] + 1j · tensor[:, :, 1]

    Parameters
    ----------
    tensor : np.ndarray
        Real-valued tensor of shape ``(d, d, 2)``.

    Returns
    -------
    np.ndarray
        Complex density matrix of shape ``(d, d)`` with dtype ``complex128``.

    Raises
    ------
    ValueError
        If *tensor* does not have exactly 3 dimensions or the last axis
        is not of size 2.

    Examples
    --------
    >>> t = np.zeros((4, 4, 2))
    >>> t[0, 0, 0] = 0.5; t[1, 1, 0] = 0.5
    >>> rho = tensor_to_density_matrix(t)
    >>> rho.shape
    (4, 4)
    """
    tensor = np.asarray(tensor)
    if tensor.ndim != 3:
        raise ValueError(
            f"Expected a 3-D tensor (d, d, 2), got {tensor.ndim}-D array."
        )
    if tensor.shape[-1] != 2:
        raise ValueError(
            f"Last axis must be 2 (real, imag), got {tensor.shape[-1]}."
        )

    return tensor[..., 0].astype(np.float64) + 1j * tensor[..., 1].astype(
        np.float64
    )


# ────────────────────────────────────────────────────────────────────────────
# Batch conversion
# ────────────────────────────────────────────────────────────────────────────
def batch_convert(
    density_matrices: np.ndarray,
) -> np.ndarray:
    """Convert an array of complex density matrices to a batch of CNN tensors.

    Vectorised implementation — avoids Python-level loops for large
    datasets (e.g., 500 k matrices in the two-qubit benchmark).

    Parameters
    ----------
    density_matrices : np.ndarray
        Array of shape ``(N, d, d)`` containing *N* complex density
        matrices, each of dimension ``d × d``.

    Returns
    -------
    np.ndarray
        Real-valued batch tensor of shape ``(N, d, d, 2)`` with
        dtype ``float64``.  Suitable for direct input to ``model.fit()``.

    Raises
    ------
    ValueError
        If *density_matrices* is not a 3-D array or the last two
        dimensions are not equal (i.e., matrices are not square).

    Examples
    --------
    >>> rhos = np.random.randn(100, 4, 4) + 1j * np.random.randn(100, 4, 4)
    >>> batch = batch_convert(rhos)
    >>> batch.shape
    (100, 4, 4, 2)
    """
    density_matrices = np.asarray(density_matrices)

    if density_matrices.ndim != 3:
        raise ValueError(
            f"Expected a 3-D array (N, d, d), got shape {density_matrices.shape}."
        )
    if density_matrices.shape[1] != density_matrices.shape[2]:
        raise ValueError(
            f"Matrices must be square: got shape "
            f"({density_matrices.shape[1]}, {density_matrices.shape[2]})."
        )

    real_part: np.ndarray = density_matrices.real.astype(np.float64)
    imag_part: np.ndarray = density_matrices.imag.astype(np.float64)
    return np.stack([real_part, imag_part], axis=-1)
