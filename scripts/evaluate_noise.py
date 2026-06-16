#!/usr/bin/env python3
"""
Evaluate Noise Robustness
===========================
Tests trained XpookyNet models against various noise channels and purity levels.

Noise channels:
  - Depolarizing noise: ε(ρ) = (1-p)·ρ + p·(I/d)
  - Amplitude damping:  energy relaxation |1⟩ → |0⟩
  - Phase damping:      loss of quantum coherence

Purity levels tested: p = {1.0, 0.83, 0.56, 0.37}

Usage:
    python scripts/evaluate_noise.py [--model-path PATH] [--quick]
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
    PURITY_LEVELS, NOISE_TYPES, DEPOLARIZING_PROBS
)
from src.data.dataset import load_dataset
from src.data.tensor_conversion import batch_convert, density_matrix_to_tensor, tensor_to_density_matrix
from src.quantum.noise import apply_noise, depolarizing_param_for_purity
from src.quantum.entanglement import purity as compute_purity
from src.evaluation.metrics import compute_classification_metrics
from src.visualization.plots import (
    plot_purity_degradation, plot_accuracy_vs_noise, plot_mcc_vs_noise
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate noise robustness")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to trained classifier model")
    parser.add_argument("--quick", action="store_true",
                        help="Use subset of test data")
    parser.add_argument("--n-test", type=int, default=5000,
                        help="Number of test samples to use")
    args = parser.parse_args()

    # Find model
    if args.model_path is None:
        args.model_path = os.path.join(MODELS_DIR,
                                        "two_qubit_xpookynet_classifier.keras")
    if not os.path.exists(args.model_path):
        print(f"ERROR: Model not found at {args.model_path}")
        print("Run 'python scripts/train_two_qubit.py' first.")
        sys.exit(1)

    print("=" * 70)
    print("XpookyNet — Noise Robustness Evaluation")
    print("=" * 70)

    # Load model and dataset
    model = tf.keras.models.load_model(args.model_path)
    dataset = load_dataset(os.path.join(DATA_DIR, "two_qubit", "dataset.npz"))

    # Use subset for speed
    n_test = min(args.n_test, len(dataset['X_test']))
    X_test_dm = np.array([tensor_to_density_matrix(x) for x in dataset['X_test'][:n_test]])
    y_test = dataset['y_test'][:n_test]

    all_results = {}

    for noise_type in NOISE_TYPES:
        print(f"\n--- {noise_type.upper()} NOISE ---")
        noise_results = {}

        # Determine noise parameters for each purity level
        if noise_type == "depolarizing":
            params = DEPOLARIZING_PROBS
        else:
            params = [0.0, 0.10, 0.30, 0.50]

        for param in params:
            # Apply noise to each test density matrix
            noisy_dms = np.array([
                apply_noise(dm, noise_type, param) for dm in X_test_dm
            ])

            # Measure actual purity
            purities = [compute_purity(dm) for dm in noisy_dms[:100]]
            avg_purity = float(np.mean(purities))

            # Convert to tensors and predict
            X_noisy = batch_convert(noisy_dms)
            y_pred_probs = model.predict(X_noisy, verbose=0)
            y_pred = np.argmax(y_pred_probs, axis=1)
            y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test

            metrics = compute_classification_metrics(y_true, y_pred)
            metrics["purity"] = avg_purity

            noise_results[param] = metrics

            print(f"  param={param:.2f} | purity={avg_purity:.3f} | "
                  f"acc={metrics['accuracy']:.4f} | mcc={metrics['mcc']:.4f} | "
                  f"fnr={metrics['fnr']:.4f}")

        all_results[noise_type] = noise_results

    # Save results
    results_path = os.path.join(METRICS_DIR, "noise_robustness.json")
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    # Generate plots
    plot_purity_degradation(
        all_results,
        os.path.join(FIGURES_DIR, "purity_degradation.png")
    )
    plot_accuracy_vs_noise(
        all_results,
        os.path.join(FIGURES_DIR, "accuracy_vs_noise.png")
    )
    plot_mcc_vs_noise(
        all_results,
        os.path.join(FIGURES_DIR, "mcc_vs_noise.png")
    )

    print(f"Plots saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
