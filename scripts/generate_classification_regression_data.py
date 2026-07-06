#!/usr/bin/env python3
"""
Generate Unified Classification & Regression Dataset for 2 and 3 Qubits
========================================================================
Generates random 2-qubit and 3-qubit density matrices labeled as:
1. Binary classification: Separable (0) vs. Entangled (1)
2. Continuous regression: Degree of entanglement
   - 2-qubit: Entanglement of Formation (EoF) via Wootters' concurrence
   - 3-qubit: Maximum Negativity over all bipartitions (A|BC, B|AC, C|AB)

Usage:
    python scripts/generate_classification_regression_data.py [--qubits 2 3] [--samples N] [--quick] [--seed S]
"""

import sys
import os
import argparse
import time
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    TWO_QUBIT_SAMPLES, TWO_QUBIT_SAMPLES_QUICK,
    THREE_QUBIT_SAMPLES, THREE_QUBIT_SAMPLES_QUICK,
    DATA_DIR, RANDOM_SEED
)
from src.quantum.state_generation import (
    generate_two_qubit_dataset,
    generate_three_qubit_binary_dataset
)
from src.data.dataset import create_dataset, save_dataset


def main():
    parser = argparse.ArgumentParser(description="Generate 2-qubit and 3-qubit datasets for classification and regression")
    parser.add_argument("--qubits", type=int, nargs="+", default=[2, 3], choices=[2, 3],
                        help="Qubit system sizes to generate")
    parser.add_argument("--quick", action="store_true",
                        help="Use reduced sample counts for quick testing")
    parser.add_argument("--samples", type=int, default=None,
                        help="Override number of samples per class (separable/entangled)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    print("=" * 75)
    print("XpookyNet — Unified Dataset Generation for Classification & Regression")
    print("=" * 75)
    print(f"Qubits:      {args.qubits}")
    print(f"Quick mode:  {args.quick}")
    print(f"Random seed: {args.seed}")
    print("=" * 75)

    for q in args.qubits:
        print(f"\n>>> Processing {q}-Qubit System...")
        
        # Determine number of samples
        if args.samples is not None:
            n_samples = args.samples
        else:
            if q == 2:
                n_samples = TWO_QUBIT_SAMPLES_QUICK if args.quick else TWO_QUBIT_SAMPLES
            else:
                # 3-qubit sample counts (per class)
                n_samples = THREE_QUBIT_SAMPLES_QUICK if args.quick else THREE_QUBIT_SAMPLES

        print(f"  Target: {n_samples:,} separable + {n_samples:,} entangled = {2 * n_samples:,} total samples")
        
        start = time.time()
        
        # 1. State generation
        if q == 2:
            print("  Generating states...")
            raw_data = generate_two_qubit_dataset(
                n_entangled=n_samples,
                n_separable=n_samples,
                seed=args.seed
            )
            # Map labels and EoF values
            density_matrices = raw_data['density_matrices']
            labels = raw_data['labels']
            entanglement_degrees = raw_data['eof_values']
            metric_name = "Entanglement of Formation (EoF)"
        else:
            print("  Generating states...")
            raw_data = generate_three_qubit_binary_dataset(
                n_entangled=n_samples,
                n_separable=n_samples,
                seed=args.seed
            )
            density_matrices = raw_data['density_matrices']
            labels = raw_data['labels']
            entanglement_degrees = raw_data['entanglement_degrees']
            metric_name = "Normalized Maximum Negativity"

        gen_time = time.time() - start
        print(f"  Generated in {gen_time:.1f}s")
        print(f"  Separable count: {np.sum(labels == 0):,}")
        print(f"  Entangled count: {np.sum(labels == 1):,}")
        print(f"  {metric_name} range: [{entanglement_degrees.min():.6f}, {entanglement_degrees.max():.6f}]")

        # 2. Create Train/Val/Test Splits & Convert to Tensors
        print("  Creating splits and converting to CNN tensors...")
        dataset = create_dataset(
            density_matrices=density_matrices,
            labels=labels,
            eof_values=entanglement_degrees,
            random_seed=args.seed
        )

        # 3. Save Dataset
        save_path = os.path.join(DATA_DIR, f"{'two' if q == 2 else 'three'}_qubit")
        os.makedirs(save_path, exist_ok=True)
        filepath = os.path.join(save_path, "dataset_class_reg.npz")
        save_dataset(dataset, filepath)
        
        total_time = time.time() - start
        print(f"  Done in {total_time:.1f}s. Saved to: {filepath}")

    print("\n" + "=" * 75)
    print("All datasets generated successfully!")
    print("=" * 75)


if __name__ == "__main__":
    main()
