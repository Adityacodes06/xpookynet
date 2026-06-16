#!/usr/bin/env python3
"""
Train Three-Qubit Multi-Class Classifier
==========================================
Trains XpookyNet for 5-class entanglement classification on three-qubit states.

Usage:
    python scripts/train_three_qubit.py [--model xpookynet|extended] [--epochs N]
"""

import sys
import os
import argparse
import time

# Force TensorFlow to initialize first to prevent circular import bugs in Keras
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    DATA_DIR, MODELS_DIR, FIGURES_DIR, EPOCHS, BATCH_SIZE,
    THREE_QUBIT_TENSOR_SHAPE, THREE_QUBIT_CLASS_NAMES, THREE_QUBIT_NUM_CLASSES
)
from src.data.dataset import load_dataset
from src.training.train_classifier import train_multiclass_classifier
from src.evaluation.evaluate import evaluate_classifier
from src.visualization.plots import plot_training_history, plot_confusion_matrix


def main():
    parser = argparse.ArgumentParser(description="Train three-qubit classifier")
    parser.add_argument("--model", choices=["xpookynet", "extended"],
                        default="xpookynet")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.epochs = min(args.epochs, 10)

    print("=" * 70)
    print("XpookyNet — Three-Qubit Multi-Class Training")
    print("=" * 70)

    dataset_path = os.path.join(DATA_DIR, "three_qubit", "dataset.npz")
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        print("Run 'python scripts/generate_three_qubit_data.py' first.")
        sys.exit(1)

    print("\n[1/3] Loading dataset...")
    dataset = load_dataset(dataset_path)
    print(f"  Train: {len(dataset['X_train'])} samples")

    print(f"\n[2/3] Training multi-class classifier ({args.model})...")
    start = time.time()
    classifier, history = train_multiclass_classifier(
        dataset,
        model_name=args.model,
        num_classes=THREE_QUBIT_NUM_CLASSES,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    train_time = time.time() - start
    print(f"  Training time: {train_time:.1f}s")

    cls_path = os.path.join(MODELS_DIR, f"three_qubit_{args.model}_classifier.keras")
    classifier.save(cls_path)

    print("\n[3/3] Evaluating...")
    results = evaluate_classifier(
        classifier, dataset['X_test'], dataset['y_test'],
        class_names=THREE_QUBIT_CLASS_NAMES
    )
    print(f"  Accuracy: {results['accuracy']:.4f}")

    plot_training_history(
        history,
        os.path.join(FIGURES_DIR, f"three_qubit_{args.model}_history.png")
    )
    plot_confusion_matrix(
        results['confusion_matrix'],
        THREE_QUBIT_CLASS_NAMES,
        f"Three-Qubit Classification ({args.model})",
        os.path.join(FIGURES_DIR, f"three_qubit_{args.model}_confusion.png")
    )

    print(f"\nDone! Results saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
