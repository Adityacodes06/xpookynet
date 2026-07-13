#!/usr/bin/env python3
"""
Generate 1-Million Two-Qubit Dataset for Semi-Supervised Learning
==================================================================
Generates 1,000,000 two-qubit density matrices:
  - 500,000 LABELED samples (250K entangled + 250K separable) with ground-truth EoF
  - 500,000 UNLABELED samples (random density matrices, no EoF computed)

The labeled portion follows the exact XpookyNet paper procedure:
  1. Generate random density matrices via Ginibre ensemble
  2. Compute EoF via Wootters' concurrence (labeled only)
  3. Label: EoF > 0 → entangled (1), EoF == 0 → separable (0)

The unlabeled portion skips EoF computation for ~10x faster generation.

Usage:
    python scripts/generate_million_dataset.py [--labeled N] [--unlabeled N] [--seed S]
"""

import sys
import os
import argparse
import time
import gc
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    SEMI_SUPERVISED_LABELED_PER_CLASS,
    SEMI_SUPERVISED_UNLABELED,
    GENERATION_CHUNK_SIZE,
    DATA_DIR, RANDOM_SEED
)
from src.quantum.state_generation import (
    generate_random_density_matrix,
    generate_separable_state
)
from src.quantum.entanglement import (
    entanglement_of_formation,
    is_entangled_ppt
)
from src.data.tensor_conversion import batch_convert
from src.data.dataset import create_dataset, save_dataset


def generate_labeled_entangled(n_samples, seed=42, chunk_size=10_000):
    """Generate labeled entangled states with EoF values, in chunks."""
    np.random.seed(seed)
    all_rhos = []
    all_eofs = []
    
    print(f"  Generating {n_samples:,} labeled entangled states...")
    count = 0
    attempts = 0
    report_interval = max(1, n_samples // 20)
    
    while count < n_samples:
        rho = generate_random_density_matrix(4)
        eof = entanglement_of_formation(rho)
        attempts += 1
        
        if eof > 1e-4:
            all_rhos.append(rho)
            all_eofs.append(eof)
            count += 1
            
            if count % report_interval == 0:
                accept_rate = count / attempts * 100
                print(f"    Progress: {count:,}/{n_samples:,} "
                      f"({count/n_samples*100:.1f}%) "
                      f"[accept rate: {accept_rate:.1f}%]")
    
    print(f"    Done. Total attempts: {attempts:,}, accept rate: {count/attempts*100:.1f}%")
    return np.array(all_rhos, dtype=complex), np.array(all_eofs, dtype=float)


def generate_labeled_separable(n_samples, seed=43, chunk_size=10_000):
    """Generate labeled separable states (EoF = 0), in chunks."""
    np.random.seed(seed)
    all_rhos = []
    
    print(f"  Generating {n_samples:,} labeled separable states...")
    count = 0
    attempts = 0
    report_interval = max(1, n_samples // 20)
    
    while count < n_samples:
        # Convex combination of 2-5 product states for realistic separable states
        num_terms = np.random.randint(2, 6)
        probs = np.random.dirichlet(np.ones(num_terms))
        rho = np.zeros((4, 4), dtype=complex)
        for p in probs:
            rho += p * generate_separable_state(2, 2)
        
        attempts += 1
        
        # Verify separability via PPT criterion
        if not is_entangled_ppt(rho):
            all_rhos.append(rho)
            count += 1
            
            if count % report_interval == 0:
                accept_rate = count / attempts * 100
                print(f"    Progress: {count:,}/{n_samples:,} "
                      f"({count/n_samples*100:.1f}%) "
                      f"[accept rate: {accept_rate:.1f}%]")
    
    print(f"    Done. Total attempts: {attempts:,}, accept rate: {count/attempts*100:.1f}%")
    return np.array(all_rhos, dtype=complex)


def generate_unlabeled(n_samples, seed=44):
    """Generate unlabeled random density matrices (no EoF computation)."""
    np.random.seed(seed)
    all_rhos = []
    
    print(f"  Generating {n_samples:,} unlabeled density matrices...")
    report_interval = max(1, n_samples // 20)
    
    for i in range(n_samples):
        rho = generate_random_density_matrix(4)
        all_rhos.append(rho)
        
        if (i + 1) % report_interval == 0:
            print(f"    Progress: {i+1:,}/{n_samples:,} ({(i+1)/n_samples*100:.1f}%)")
    
    print(f"    Done.")
    return np.array(all_rhos, dtype=complex)


def main():
    parser = argparse.ArgumentParser(
        description="Generate 1M two-qubit dataset for semi-supervised learning"
    )
    parser.add_argument("--labeled-per-class", type=int,
                        default=SEMI_SUPERVISED_LABELED_PER_CLASS,
                        help="Number of labeled samples per class (default: 250K)")
    parser.add_argument("--unlabeled", type=int,
                        default=SEMI_SUPERVISED_UNLABELED,
                        help="Number of unlabeled samples (default: 500K)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Random seed for reproducibility")
    args = parser.parse_args()
    
    n_labeled_per_class = args.labeled_per_class
    n_unlabeled = args.unlabeled
    n_total = 2 * n_labeled_per_class + n_unlabeled
    
    print("=" * 75)
    print("XpookyNet — 1M Two-Qubit Dataset Generation (Semi-Supervised)")
    print("=" * 75)
    print(f"  Labeled entangled samples:  {n_labeled_per_class:,}")
    print(f"  Labeled separable samples:  {n_labeled_per_class:,}")
    print(f"  Total labeled samples:      {2 * n_labeled_per_class:,}")
    print(f"  Unlabeled samples:          {n_unlabeled:,}")
    print(f"  TOTAL samples:              {n_total:,}")
    print(f"  Random seed:                {args.seed}")
    print("=" * 75)
    
    total_start = time.time()
    
    # ──────── Step 1: Generate labeled entangled states ────────
    print(f"\n[1/4] Generating labeled entangled states...")
    t0 = time.time()
    entangled_rhos, entangled_eofs = generate_labeled_entangled(
        n_labeled_per_class, seed=args.seed
    )
    t1 = time.time()
    print(f"  Entangled generation time: {t1-t0:.1f}s")
    print(f"  EoF range: [{entangled_eofs.min():.6f}, {entangled_eofs.max():.6f}]")
    
    # ──────── Step 2: Generate labeled separable states ────────
    print(f"\n[2/4] Generating labeled separable states...")
    t0 = time.time()
    separable_rhos = generate_labeled_separable(
        n_labeled_per_class, seed=args.seed + 1
    )
    t1 = time.time()
    print(f"  Separable generation time: {t1-t0:.1f}s")
    
    # ──────── Step 3: Generate unlabeled states ────────
    print(f"\n[3/4] Generating unlabeled density matrices (fast — no EoF)...")
    t0 = time.time()
    unlabeled_rhos = generate_unlabeled(n_unlabeled, seed=args.seed + 2)
    t1 = time.time()
    print(f"  Unlabeled generation time: {t1-t0:.1f}s")
    
    # ──────── Step 4: Assemble and save ────────
    print(f"\n[4/4] Assembling dataset and creating splits...")
    
    # Combine labeled data
    labeled_rhos = np.concatenate([entangled_rhos, separable_rhos], axis=0)
    labeled_labels = np.concatenate([
        np.ones(n_labeled_per_class, dtype=int),
        np.zeros(n_labeled_per_class, dtype=int)
    ])
    labeled_eofs = np.concatenate([
        entangled_eofs,
        np.zeros(n_labeled_per_class, dtype=float)
    ])
    
    # Shuffle labeled data
    np.random.seed(args.seed)
    perm = np.random.permutation(len(labeled_labels))
    labeled_rhos = labeled_rhos[perm]
    labeled_labels = labeled_labels[perm]
    labeled_eofs = labeled_eofs[perm]
    
    print(f"  Labeled dataset: {len(labeled_labels):,} samples")
    print(f"    Entangled: {np.sum(labeled_labels == 1):,}")
    print(f"    Separable: {np.sum(labeled_labels == 0):,}")
    print(f"    EoF range: [{labeled_eofs.min():.6f}, {labeled_eofs.max():.6f}]")
    print(f"  Unlabeled dataset: {len(unlabeled_rhos):,} samples")
    
    # Create train/val/test splits for labeled data
    print("  Creating train/val/test splits for labeled data...")
    labeled_dataset = create_dataset(
        density_matrices=labeled_rhos,
        labels=labeled_labels,
        eof_values=labeled_eofs,
        random_seed=args.seed
    )
    
    # Convert unlabeled density matrices to CNN tensors
    print("  Converting unlabeled density matrices to CNN tensors...")
    unlabeled_tensors = batch_convert(unlabeled_rhos)
    
    # Combine into final save dict
    save_dict = dict(labeled_dataset)  # X_train, X_val, X_test, y_train, y_val, y_test, eof_*
    save_dict['X_unlabeled'] = unlabeled_tensors
    save_dict['rho_unlabeled'] = unlabeled_rhos  # Keep raw density matrices for ground-truth later
    
    # Save
    save_path = os.path.join(DATA_DIR, "two_qubit")
    os.makedirs(save_path, exist_ok=True)
    filepath = os.path.join(save_path, "dataset_million.npz")
    
    print(f"  Saving dataset to: {filepath}")
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    np.savez_compressed(filepath, **save_dict)
    
    total_time = time.time() - total_start
    
    # Print summary
    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"\n{'=' * 75}")
    print(f"Dataset generation complete!")
    print(f"  File: {filepath}")
    print(f"  File size: {file_size_mb:.1f} MB")
    print(f"  Labeled train samples: {len(labeled_dataset['X_train']):,}")
    print(f"  Labeled val samples:   {len(labeled_dataset['X_val']):,}")
    print(f"  Labeled test samples:  {len(labeled_dataset['X_test']):,}")
    print(f"  Unlabeled samples:     {len(unlabeled_tensors):,}")
    print(f"  Total generation time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"{'=' * 75}")


if __name__ == "__main__":
    main()
