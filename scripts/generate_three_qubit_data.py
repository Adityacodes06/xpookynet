#!/usr/bin/env python3
"""
Generate Three-Qubit Dataset
===============================
Generates random three-qubit density matrices across 5 entanglement classes.

Usage:
    python scripts/generate_three_qubit_data.py [--quick] [--samples N] [--seed S]

Five entanglement classes:
  0: Fully Separable  — |A⟩⊗|B⟩⊗|C⟩
  1: AB|C Partial     — entangled A,B with separable C
  2: A|BC Partial     — separable A with entangled B,C
  3: AC|B Partial     — entangled A,C with separable B
  4: Fully Entangled  — GHZ, W, and other genuinely tripartite entangled states
"""

# Force TensorFlow to initialize first to prevent circular import bugs in Keras
import tensorflow as tf
import sys
import os
import argparse
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    THREE_QUBIT_SAMPLES, THREE_QUBIT_SAMPLES_QUICK, DATA_DIR,
    RANDOM_SEED, THREE_QUBIT_CLASS_NAMES
)
from src.quantum.state_generation import generate_three_qubit_dataset
from src.data.tensor_conversion import batch_convert
from src.data.dataset import create_dataset, save_dataset


def main():
    parser = argparse.ArgumentParser(description="Generate three-qubit dataset")
    parser.add_argument("--quick", action="store_true",
                        help="Use reduced sample count for quick testing")
    parser.add_argument("--samples", type=int, default=None,
                        help="Number of samples per class")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    if args.samples is not None:
        n_per_class = args.samples
    elif args.quick:
        n_per_class = THREE_QUBIT_SAMPLES_QUICK
    else:
        n_per_class = THREE_QUBIT_SAMPLES

    n_classes = len(THREE_QUBIT_CLASS_NAMES)

    print("=" * 70)
    print("XpookyNet — Three-Qubit Dataset Generation")
    print("=" * 70)
    print(f"  Classes:           {n_classes}")
    print(f"  Samples per class: {n_per_class:,}")
    print(f"  Total samples:     {n_classes * n_per_class:,}")
    print(f"  Random seed:       {args.seed}")
    for i, name in enumerate(THREE_QUBIT_CLASS_NAMES):
        print(f"    Class {i}: {name}")
    print("=" * 70)

    start = time.time()
    print("\n[1/3] Generating three-qubit states...")
    raw_data = generate_three_qubit_dataset(
        n_per_class=n_per_class,
        seed=args.seed
    )
    gen_time = time.time() - start
    print(f"  Done in {gen_time:.1f}s")
    for i, name in enumerate(THREE_QUBIT_CLASS_NAMES):
        count = np.sum(raw_data['labels'] == i)
        print(f"    Class {i} ({name}): {count:,}")

    print("\n[2/3] Converting to CNN tensors...")
    tensors = batch_convert(raw_data['density_matrices'])
    print(f"  Tensor shape: {tensors.shape}")

    print("\n[3/3] Creating splits and saving...")
    dataset = create_dataset(
        density_matrices=raw_data['density_matrices'],
        labels=raw_data['labels']
    )

    save_path = os.path.join(DATA_DIR, "three_qubit")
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
