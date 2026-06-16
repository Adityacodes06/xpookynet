#!/usr/bin/env python3
"""
Evaluate Incomplete Tomography
=================================
Tests how XpookyNet performs when density matrices are reconstructed
from incomplete quantum state tomography measurements.

Full tomography for 2 qubits requires 15 independent Pauli measurements.
We progressively reduce measurements and evaluate classification accuracy.

Usage:
    python scripts/evaluate_tomography.py [--model-path PATH] [--quick]
"""

# Force TensorFlow to initialize first to prevent circular import bugs in Keras
import tensorflow as tf
import sys
import os
import argparse
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    DATA_DIR, MODELS_DIR, FIGURES_DIR, METRICS_DIR,
    TOMOGRAPHY_MEASUREMENT_COUNTS
)
from src.data.dataset import load_dataset
from src.data.tensor_conversion import batch_convert, tensor_to_density_matrix
from src.quantum.tomography import simulate_incomplete_tomography
from src.evaluation.metrics import compute_classification_metrics
from src.visualization.plots import plot_accuracy_vs_measurements


def main():
    parser = argparse.ArgumentParser(description="Evaluate incomplete tomography")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-test", type=int, default=5000)
    args = parser.parse_args()

    if args.model_path is None:
        args.model_path = os.path.join(MODELS_DIR,
                                        "two_qubit_xpookynet_classifier.keras")
    if not os.path.exists(args.model_path):
        print(f"ERROR: Model not found at {args.model_path}")
        sys.exit(1)

    print("=" * 70)
    print("XpookyNet — Incomplete Tomography Evaluation")
    print("=" * 70)

    model = tf.keras.models.load_model(args.model_path)
    dataset = load_dataset(os.path.join(DATA_DIR, "two_qubit", "dataset.npz"))

    n_test = min(args.n_test, len(dataset['X_test']))
    X_test_dm = np.array([tensor_to_density_matrix(x) for x in dataset['X_test'][:n_test]])
    y_test = dataset['y_test'][:n_test]
    y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test

    results = {"n_measurements": [], "accuracy": [], "mcc": [], "fnr": []}

    for n_meas in TOMOGRAPHY_MEASUREMENT_COUNTS:
        print(f"\n--- {n_meas} measurements (out of 15) ---")

        # Apply incomplete tomography to each test state
        degraded_dms = np.array([
            simulate_incomplete_tomography(dm, n_meas, seed=i)
            for i, dm in enumerate(X_test_dm)
        ])

        # Convert and predict
        X_degraded = batch_convert(degraded_dms)
        y_pred_probs = model.predict(X_degraded, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)

        metrics = compute_classification_metrics(y_true, y_pred)

        results["n_measurements"].append(n_meas)
        results["accuracy"].append(metrics["accuracy"])
        results["mcc"].append(metrics["mcc"])
        results["fnr"].append(metrics["fnr"])

        print(f"  accuracy={metrics['accuracy']:.4f} | "
              f"mcc={metrics['mcc']:.4f} | fnr={metrics['fnr']:.4f}")

    # Save results
    results_path = os.path.join(METRICS_DIR, "incomplete_tomography.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Plot
    plot_accuracy_vs_measurements(
        results,
        os.path.join(FIGURES_DIR, "accuracy_vs_measurements.png")
    )

    print(f"\nResults saved to: {results_path}")
    print(f"Plot saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
