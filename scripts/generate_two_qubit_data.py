#!/usr/bin/env python3
"""
Generate Two-Qubit Dataset
============================
Generates random two-qubit density matrices and labels them as entangled or
separable using the Entanglement of Formation (EoF) criterion.

Usage:
    python scripts/generate_two_qubit_data.py [--quick] [--samples N] [--seed S]

The dataset follows the exact procedure from the XpookyNet paper:
1. Generate random density matrices via Ginibre ensemble (QuTiP rand_dm)
2. Compute EoF via Wootters' concurrence
3. Label: EoF > 0 → entangled (1), EoF == 0 → separable (0)
4. Store density matrices, labels, and EoF values
"""

import sys
import os
import argparse
import time
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    TWO_QUBIT_SAMPLES, TWO_QUBIT_SAMPLES_QUICK, DATA_DIR, RANDOM_SEED
)
from src.quantum.state_generation import generate_two_qubit_dataset
from src.data.tensor_conversion import batch_convert
from src.data.dataset import create_dataset, save_dataset


def main():
    parser = argparse.ArgumentParser(description="Generate two-qubit dataset")
    parser.add_argument("--quick", action="store_true",
                        help="Use reduced sample count for quick testing")
    parser.add_argument("--samples", type=int, default=None,
                        help="Number of samples per class (overrides default)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    # Determine sample count
    if args.samples is not None:
        n_samples = args.samples
    elif args.quick:
        n_samples = TWO_QUBIT_SAMPLES_QUICK
    else:
        n_samples = TWO_QUBIT_SAMPLES

    print("=" * 70)
    print("XpookyNet — Two-Qubit Dataset Generation")
    print("=" * 70)
    print(f"  Entangled samples: {n_samples:,}")
    print(f"  Separable samples: {n_samples:,}")
    print(f"  Total samples:     {2 * n_samples:,}")
    print(f"  Random seed:       {args.seed}")
    print("=" * 70)

    # Step 1: Generate density matrices with labels
    start = time.time()
    print("\n[1/3] Generating random density matrices...")
    raw_data = generate_two_qubit_dataset(
        n_entangled=n_samples,
        n_separable=n_samples,
        seed=args.seed
    )
    gen_time = time.time() - start
    print(f"  Done in {gen_time:.1f}s")
    print(f"  Entangled: {np.sum(raw_data['labels'] == 1):,}")
    print(f"  Separable: {np.sum(raw_data['labels'] == 0):,}")
    print(f"  EoF range: [{raw_data['eof_values'].min():.6f}, "
          f"{raw_data['eof_values'].max():.6f}]")

    # Step 2: Convert to CNN tensors
    print("\n[2/3] Converting density matrices to CNN tensors...")
    tensors = batch_convert(raw_data['density_matrices'])
    print(f"  Tensor shape: {tensors.shape}")

    # Step 3: Create and save dataset
    print("\n[3/3] Creating train/val/test splits and saving...")
    dataset = create_dataset(
        density_matrices=raw_data['density_matrices'],
        labels=raw_data['labels'],
        eof_values=raw_data['eof_values']
    )

    save_path = os.path.join(DATA_DIR, "two_qubit")
    os.makedirs(save_path, exist_ok=True)
    filepath = os.path.join(save_path, "dataset.npz")
    save_dataset(dataset, filepath)

    total_time = time.time() - start
    print(f"\n{'=' * 70}")
    print(f"Dataset saved to: {filepath}")
    print(f"Total time: {total_time:.1f}s")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
