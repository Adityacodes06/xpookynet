#!/usr/bin/env python3
"""
Generate Readable Datasets for XpookyNet CNN
=============================================
Generates two-qubit and three-qubit datasets and saves them in:
  1. .npz  — NumPy compressed arrays (direct CNN input)
  2. .csv  — Human-readable CSV files for inspection

Usage:
    python scripts/generate_readable_datasets.py --samples 1000
    python scripts/generate_readable_datasets.py --samples 500 --qubits 2
    python scripts/generate_readable_datasets.py --samples 500 --qubits 3
"""

import sys
import os
import argparse
import time
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import DATA_DIR, RANDOM_SEED
from src.quantum.state_generation import (
    generate_two_qubit_dataset,
    generate_three_qubit_binary_dataset
)
from src.data.dataset import create_dataset, save_dataset


def save_as_csv(X, y, eof, filepath, dim):
    """
    Save dataset as a human-readable CSV file.
    
    Each row contains:
      - sample_index
      - label (0=Separable, 1=Entangled)
      - eof (Entanglement measure)
      - flattened real parts of density matrix (d*d values)
      - flattened imaginary parts of density matrix (d*d values)
    """
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header
        real_cols = [f"re_{r}_{c}" for r in range(dim) for c in range(dim)]
        imag_cols = [f"im_{r}_{c}" for r in range(dim) for c in range(dim)]
        header = ["sample_index", "label", "label_name", "eof"] + real_cols + imag_cols
        writer.writerow(header)
        
        # Data rows
        for i in range(len(X)):
            real_part = X[i, :, :, 0].flatten().tolist()
            imag_part = X[i, :, :, 1].flatten().tolist()
            label_name = "Entangled" if y[i] == 1 else "Separable"
            row = [i, int(y[i]), label_name, f"{eof[i]:.8f}"] + \
                  [f"{v:.8f}" for v in real_part] + \
                  [f"{v:.8f}" for v in imag_part]
            writer.writerow(row)
    
    print(f"  CSV saved: {filepath} ({len(X)} rows)")


def save_density_matrices_csv(density_matrices, labels, eof_values, filepath, dim):
    """
    Save raw density matrices in a more visual format — one matrix per block.
    """
    with open(filepath, 'w') as f:
        for i in range(len(density_matrices)):
            rho = density_matrices[i]
            label = "Entangled" if labels[i] == 1 else "Separable"
            f.write(f"# Sample {i} | Label: {label} (y={labels[i]}) | EoF: {eof_values[i]:.8f}\n")
            f.write(f"# Hermitian: {np.allclose(rho, rho.conj().T)} | Trace: {np.real(np.trace(rho)):.10f}\n")
            for r in range(dim):
                row_str = "  ".join(f"{rho[r,c].real:+.6f}{rho[r,c].imag:+.6f}j" for c in range(dim))
                f.write(row_str + "\n")
            f.write("\n")
    
    print(f"  Matrices saved: {filepath} ({len(density_matrices)} matrices)")


def generate_and_save(n_qubits, n_samples, seed):
    """Generate dataset for given qubit count and save in all formats."""
    dim = 2 ** n_qubits
    qubit_name = "two" if n_qubits == 2 else "three"
    
    print(f"\n{'=' * 70}")
    print(f"  Generating {n_qubits}-Qubit Dataset: {n_samples} per class = {2*n_samples} total")
    print(f"{'=' * 70}")
    
    start = time.time()
    
    # 1. Generate raw density matrices
    print("\n[1/4] Generating quantum states...")
    if n_qubits == 2:
        raw_data = generate_two_qubit_dataset(
            n_entangled=n_samples,
            n_separable=n_samples,
            seed=seed
        )
        density_matrices = raw_data['density_matrices']
        labels = raw_data['labels']
        eof_values = raw_data['eof_values']
        metric = "EoF"
    else:
        raw_data = generate_three_qubit_binary_dataset(
            n_entangled=n_samples,
            n_separable=n_samples,
            seed=seed
        )
        density_matrices = raw_data['density_matrices']
        labels = raw_data['labels']
        eof_values = raw_data['entanglement_degrees']
        metric = "Max Negativity"

    print(f"  Separable: {np.sum(labels == 0)}")
    print(f"  Entangled: {np.sum(labels == 1)}")
    print(f"  {metric} range: [{eof_values.min():.6f}, {eof_values.max():.6f}]")
    
    # 2. Create train/val/test splits with CNN tensors
    print("\n[2/4] Creating train/val/test splits...")
    dataset = create_dataset(
        density_matrices=density_matrices,
        labels=labels,
        eof_values=eof_values,
        random_seed=seed
    )
    
    # 3. Save as .npz (CNN-ready format)
    print("\n[3/4] Saving .npz (CNN input format)...")
    save_dir = os.path.join(DATA_DIR, f"{qubit_name}_qubit")
    os.makedirs(save_dir, exist_ok=True)
    
    npz_path = os.path.join(save_dir, "dataset_class_reg.npz")
    save_dataset(dataset, npz_path)
    
    # 4. Save as CSV (human-readable)
    print("\n[4/4] Saving CSV files (human-readable)...")
    csv_dir = os.path.join(save_dir, "csv")
    os.makedirs(csv_dir, exist_ok=True)
    
    # Per-split CSVs (CNN tensor format — ready for loading)
    for split in ['train', 'val', 'test']:
        X = dataset[f'X_{split}']
        y = dataset[f'y_{split}']
        eof = dataset.get(f'eof_{split}', np.zeros(len(y)))
        csv_path = os.path.join(csv_dir, f"{split}.csv")
        save_as_csv(X, y, eof, csv_path, dim)
    
    # Full dataset CSV (all splits combined)
    X_all = np.concatenate([dataset['X_train'], dataset['X_val'], dataset['X_test']])
    y_all = np.concatenate([dataset['y_train'], dataset['y_val'], dataset['y_test']])
    eof_all = np.concatenate([
        dataset.get('eof_train', np.zeros(len(dataset['y_train']))),
        dataset.get('eof_val', np.zeros(len(dataset['y_val']))),
        dataset.get('eof_test', np.zeros(len(dataset['y_test'])))
    ])
    save_as_csv(X_all, y_all, eof_all, os.path.join(csv_dir, "full_dataset.csv"), dim)
    
    # Visual density matrix file
    save_density_matrices_csv(
        density_matrices, labels, eof_values,
        os.path.join(csv_dir, "density_matrices_readable.txt"), dim
    )
    
    elapsed = time.time() - start
    print(f"\n  Done in {elapsed:.1f}s")
    print(f"  Output directory: {save_dir}/")
    print(f"  Files created:")
    print(f"    - dataset_class_reg.npz        (CNN input - np.load())")
    print(f"    - csv/train.csv                 (training split)")
    print(f"    - csv/val.csv                   (validation split)")
    print(f"    - csv/test.csv                  (test split)")
    print(f"    - csv/full_dataset.csv          (all data combined)")
    print(f"    - csv/density_matrices_readable.txt  (visual inspection)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate XpookyNet datasets in readable formats"
    )
    parser.add_argument("--samples", type=int, default=1000,
                        help="Number of samples per class (default: 1000)")
    parser.add_argument("--qubits", type=int, nargs="+", default=[2, 3],
                        choices=[2, 3],
                        help="Qubit systems to generate (default: 2 3)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Random seed")
    args = parser.parse_args()
    
    print("=" * 70)
    print("  XpookyNet - Dataset Generator (Readable + CNN formats)")
    print("=" * 70)
    print(f"  Samples per class: {args.samples}")
    print(f"  Qubit systems:     {args.qubits}")
    print(f"  Random seed:       {args.seed}")
    
    for q in args.qubits:
        generate_and_save(q, args.samples, args.seed)
    
    print(f"\n{'=' * 70}")
    print("  All datasets generated successfully!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
