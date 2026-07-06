#!/usr/bin/env python3
"""
Train 2-Qubit or 3-Qubit Models for Classification & Regression
================================================================
Trains XpookyNet for:
1. Binary classification (separable vs. entangled)
2. Degree of entanglement regression (concurrence/EoF for 2-qubit, negativity for 3-qubit)

Usage:
    python scripts/train_classification_regression.py --qubits [2|3] [--model xpookynet|extended] [--epochs N] [--batch-size N] [--quick]
"""

import sys
import os
import argparse
import time
import numpy as np

# Force TensorFlow to initialize first to prevent circular import bugs in Keras
import tensorflow as tf
from tensorflow.keras.utils import to_categorical

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR,
    EPOCHS, BATCH_SIZE, EARLY_STOPPING_PATIENCE
)
from src.data.dataset import load_dataset, make_tf_dataset
from src.models.xpookynet import (
    build_xpookynet_classifier, compile_classifier,
    build_xpookynet_regressor, compile_regressor
)
from src.models.xpookynet_extended import (
    build_xpookynet_extended_classifier,
    build_xpookynet_extended_regressor
)
from src.models.callbacks import get_training_callbacks
from src.evaluation.evaluate import evaluate_classifier, evaluate_regressor
from src.visualization.plots import (
    plot_training_history, plot_confusion_matrix,
    plot_regression_scatter, plot_regression_error_distribution
)


def main():
    parser = argparse.ArgumentParser(description="Train 2 or 3-qubit models for classification and regression")
    parser.add_argument("--qubits", type=int, required=True, choices=[2, 3],
                        help="Number of qubits (2 or 3)")
    parser.add_argument("--model", choices=["xpookynet", "extended"], default="xpookynet",
                        help="Model architecture backbone")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--quick", action="store_true",
                        help="Train for fewer epochs (max 10) for verification")
    parser.add_argument("--skip-regression", action="store_true",
                        help="Skip regression training")
    args = parser.parse_args()

    if args.quick:
        args.epochs = min(args.epochs, 10)

    qubit_prefix = "two_qubit" if args.qubits == 2 else "three_qubit"
    dataset_name = "dataset_class_reg.npz"
    dataset_path = os.path.join(DATA_DIR, qubit_prefix, dataset_name)

    print("=" * 75)
    print(f"XpookyNet — {args.qubits}-Qubit Classification & Regression Training")
    print("=" * 75)
    print(f"  Model backbone: {args.model}")
    print(f"  Dataset path:   {dataset_path}")
    print(f"  Epochs:         {args.epochs}")
    print(f"  Batch size:     {args.batch_size}")
    print("=" * 75)

    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        print("Please run the generation script first:")
        print(f"  python scripts/generate_classification_regression_data.py --qubits {args.qubits}")
        sys.exit(1)

    print("\n[1/5] Loading dataset...")
    dataset = load_dataset(dataset_path)
    print(f"  Train samples: {len(dataset['X_train'])}")
    print(f"  Val samples:   {len(dataset['X_val'])}")
    print(f"  Test samples:  {len(dataset['X_test'])}")

    X_train, y_train = dataset['X_train'], dataset['y_train']
    X_val, y_val = dataset['X_val'], dataset['y_val']
    X_test, y_test = dataset['X_test'], dataset['y_test']

    input_shape = X_train.shape[1:]
    print(f"  Input tensor shape: {input_shape}")

    # ──────── 1. Binary Classification ────────
    print(f"\n[2/5] Training binary classifier ({args.model})...")
    # Convert labels to one-hot encoding
    y_train_cat = to_categorical(y_train, num_classes=2)
    y_val_cat = to_categorical(y_val, num_classes=2)
    y_test_cat = to_categorical(y_test, num_classes=2)

    # Build classifier
    if args.model == "xpookynet":
        classifier = build_xpookynet_classifier(input_shape, num_classes=2)
    else:
        classifier = build_xpookynet_extended_classifier(input_shape, num_classes=2)

    compile_classifier(classifier, num_classes=2)

    # Create TF datasets
    train_ds = make_tf_dataset(X_train, y_train_cat, batch_size=args.batch_size, shuffle=True)
    val_ds = make_tf_dataset(X_val, y_val_cat, batch_size=args.batch_size, shuffle=False)

    cls_model_filename = f"{qubit_prefix}_{args.model}_classifier.keras"
    cls_model_path = os.path.join(MODELS_DIR, cls_model_filename)
    callbacks = get_training_callbacks(cls_model_path, patience=EARLY_STOPPING_PATIENCE)

    start_time = time.time()
    cls_history = classifier.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1
    )
    cls_train_time = time.time() - start_time
    print(f"  Classification training finished in {cls_train_time:.1f}s")
    print(f"  Classifier saved to: {cls_model_path}")

    # Evaluate classifier
    print("\n[3/5] Evaluating classifier on test set...")
    cls_results = evaluate_classifier(
        classifier, X_test, y_test,
        class_names=["Separable", "Entangled"]
    )
    print(f"  Accuracy: {cls_results['accuracy']:.4f}")
    print(f"  MCC:      {cls_results['mcc']:.4f}")
    print(f"  FNR:      {cls_results['fnr']:.4f}")

    # Plot classifier results
    plot_training_history(
        cls_history,
        os.path.join(FIGURES_DIR, f"{qubit_prefix}_{args.model}_cls_history.png")
    )
    plot_confusion_matrix(
        cls_results['confusion_matrix'],
        ["Separable", "Entangled"],
        f"{args.qubits}-Qubit Entanglement Classification ({args.model})",
        os.path.join(FIGURES_DIR, f"{qubit_prefix}_{args.model}_confusion.png")
    )

    # ──────── 2. Degree of Entanglement Regression ────────
    if args.skip_regression:
        print("\n[4/5] Skipping regression training as requested")
        print("[5/5] Skipped evaluation")
    elif 'eof_train' not in dataset:
        print("\n[4/5] Skipping regression: 'eof_train' target not found in dataset")
        print("[5/5] Skipped evaluation")
    else:
        print(f"\n[4/5] Training degree of entanglement regressor ({args.model})...")
        eof_train = dataset['eof_train']
        eof_val = dataset['eof_val']
        eof_test = dataset['eof_test']

        # Regression is trained ONLY on entangled states (degree of entanglement > 0)
        # We define states as entangled if label is 1 or degree > 1e-4
        train_mask = eof_train > 1e-4
        X_train_reg = X_train[train_mask]
        y_train_reg = eof_train[train_mask]

        val_mask = eof_val > 1e-4
        X_val_reg = X_val[val_mask]
        y_val_reg = eof_val[val_mask]

        test_mask = eof_test > 1e-4
        X_test_reg = X_test[test_mask]
        y_test_reg = eof_test[test_mask]

        print(f"  Regression training set size:   {len(y_train_reg):,} entangled states (filtered from {len(X_train):,})")
        print(f"  Regression validation set size: {len(y_val_reg):,} entangled states (filtered from {len(X_val):,})")
        print(f"  Regression test set size:       {len(y_test_reg):,} entangled states (filtered from {len(X_test):,})")

        # Build regressor
        if args.model == "xpookynet":
            regressor = build_xpookynet_regressor(input_shape)
        else:
            regressor = build_xpookynet_extended_regressor(input_shape)

        compile_regressor(regressor)

        reg_train_ds = make_tf_dataset(X_train_reg, y_train_reg, batch_size=args.batch_size, shuffle=True)
        reg_val_ds = make_tf_dataset(X_val_reg, y_val_reg, batch_size=args.batch_size, shuffle=False)

        reg_model_filename = f"{qubit_prefix}_{args.model}_regressor.keras"
        reg_model_path = os.path.join(MODELS_DIR, reg_model_filename)
        reg_callbacks = get_training_callbacks(reg_model_path, patience=EARLY_STOPPING_PATIENCE)

        start_time = time.time()
        reg_history = regressor.fit(
            reg_train_ds,
            validation_data=reg_val_ds,
            epochs=args.epochs,
            callbacks=reg_callbacks,
            verbose=1
        )
        reg_train_time = time.time() - start_time
        print(f"  Regression training finished in {reg_train_time:.1f}s")
        print(f"  Regressor saved to: {reg_model_path}")

        # Evaluate regressor
        print("\n[5/5] Evaluating regressor on test set...")
        reg_results = evaluate_regressor(regressor, X_test_reg, y_test_reg)
        print(f"  Mean Absolute Error (MAE): {reg_results['mae']:.6f}")
        print(f"  Mean Squared Error (MSE):  {reg_results['mse']:.6f}")
        print(f"  R² Coefficient:            {reg_results['r2']:.4f}")

        # Plot regressor results
        plot_training_history(
            reg_history,
            os.path.join(FIGURES_DIR, f"{qubit_prefix}_{args.model}_reg_history.png")
        )
        plot_regression_scatter(
            y_test_reg, np.array(reg_results['predictions']),
            os.path.join(FIGURES_DIR, f"{qubit_prefix}_{args.model}_regression_scatter.png")
        )
        plot_regression_error_distribution(
            y_test_reg, np.array(reg_results['predictions']),
            os.path.join(FIGURES_DIR, f"{qubit_prefix}_{args.model}_regression_error.png")
        )

    print("\n" + "=" * 75)
    print("Training process finished successfully!")
    print("Plots saved in:", FIGURES_DIR)
    print("=" * 75)


if __name__ == "__main__":
    main()
