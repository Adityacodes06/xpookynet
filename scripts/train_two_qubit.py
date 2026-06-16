#!/usr/bin/env python3
"""
Train Two-Qubit Models
========================
Trains XpookyNet for:
1. Binary classification (entangled vs separable)
2. EoF regression (predicting Entanglement of Formation)

Usage:
    python scripts/train_two_qubit.py [--model xpookynet|extended] [--epochs N]
                                       [--batch-size N] [--quick]
"""

import sys
import os
import argparse
import time
import numpy as np

# Force TensorFlow to initialize first to prevent circular import bugs in Keras
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR,
    EPOCHS, BATCH_SIZE, TWO_QUBIT_TENSOR_SHAPE
)
from src.data.dataset import load_dataset, make_tf_dataset
from src.data.tensor_conversion import batch_convert
from src.training.train_classifier import train_binary_classifier
from src.training.train_regressor import train_eof_regressor
from src.evaluation.evaluate import evaluate_classifier, evaluate_regressor
from src.visualization.plots import (
    plot_training_history, plot_confusion_matrix,
    plot_eof_distribution, plot_regression_scatter,
    plot_regression_error_distribution
)



def main():
    parser = argparse.ArgumentParser(description="Train two-qubit XpookyNet")
    parser.add_argument("--model", choices=["xpookynet", "extended"],
                        default="xpookynet", help="Model architecture")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--quick", action="store_true",
                        help="Quick training with fewer epochs")
    parser.add_argument("--skip-regression", action="store_true",
                        help="Skip EoF regression training")
    args = parser.parse_args()

    if args.quick:
        args.epochs = min(args.epochs, 10)

    print("=" * 70)
    print("XpookyNet — Two-Qubit Training")
    print("=" * 70)
    print(f"  Model:      {args.model}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print("=" * 70)

    # Load dataset
    dataset_path = os.path.join(DATA_DIR, "two_qubit", "dataset.npz")
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        print("Run 'python scripts/generate_two_qubit_data.py' first.")
        sys.exit(1)

    print("\n[1/5] Loading dataset...")
    dataset = load_dataset(dataset_path)
    print(f"  Train: {len(dataset['X_train'])} samples")
    print(f"  Val:   {len(dataset['X_val'])} samples")
    print(f"  Test:  {len(dataset['X_test'])} samples")

    # ──────── Binary Classification ────────
    print(f"\n[2/5] Training binary classifier ({args.model})...")
    start = time.time()
    classifier, cls_history = train_binary_classifier(
        dataset,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    cls_time = time.time() - start
    print(f"  Training time: {cls_time:.1f}s")

    # Save classifier
    cls_path = os.path.join(MODELS_DIR, f"two_qubit_{args.model}_classifier.keras")
    classifier.save(cls_path)
    print(f"  Model saved to: {cls_path}")

    # Evaluate classifier
    print("\n[3/5] Evaluating classifier...")
    cls_results = evaluate_classifier(
        classifier, dataset['X_test'], dataset['y_test'],
        class_names=["Separable", "Entangled"]
    )
    print(f"  Accuracy: {cls_results['accuracy']:.4f}")
    print(f"  MCC:      {cls_results['mcc']:.4f}")
    print(f"  FNR:      {cls_results['fnr']:.4f}")

    # Plot results
    plot_training_history(
        cls_history,
        os.path.join(FIGURES_DIR, f"two_qubit_{args.model}_cls_history.png")
    )
    plot_confusion_matrix(
        cls_results['confusion_matrix'],
        ["Separable", "Entangled"],
        f"Two-Qubit Classification ({args.model})",
        os.path.join(FIGURES_DIR, f"two_qubit_{args.model}_confusion.png")
    )

    # ──────── EoF Regression ────────
    if not args.skip_regression and 'eof_train' in dataset:
        print(f"\n[4/5] Training EoF regressor ({args.model})...")
        start = time.time()
        regressor, reg_history = train_eof_regressor(
            dataset,
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
        reg_time = time.time() - start
        print(f"  Training time: {reg_time:.1f}s")

        reg_path = os.path.join(MODELS_DIR, f"two_qubit_{args.model}_regressor.keras")
        regressor.save(reg_path)
        print(f"  Model saved to: {reg_path}")

        print("\n[5/5] Evaluating regressor...")
        reg_results = evaluate_regressor(
            regressor, dataset['X_test'], dataset['eof_test']
        )
        print(f"  MAE:  {reg_results['mae']:.6f}")
        print(f"  MSE:  {reg_results['mse']:.6f}")
        print(f"  R²:   {reg_results['r2']:.4f}")

        plot_training_history(
            reg_history,
            os.path.join(FIGURES_DIR, f"two_qubit_{args.model}_reg_history.png")
        )
        plot_regression_scatter(
            dataset['eof_test'], np.array(reg_results['predictions']),
            os.path.join(FIGURES_DIR, f"two_qubit_{args.model}_regression_scatter.png")
        )
    else:
        print("\n[4/5] Skipping EoF regression")
        print("[5/5] Skipped")

    print(f"\n{'=' * 70}")
    print("Training complete! Results saved to:", FIGURES_DIR)
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
