#!/usr/bin/env python3
"""
Semi-Supervised Training Pipeline for XpookyNet
=================================================
Implements a 3-phase semi-supervised learning pipeline:

Phase 1: Train on 500K labeled samples (supervised baseline)
Phase 2: Pseudo-label 500K unlabeled samples, filter by confidence, retrain
Phase 3: Compare supervised vs semi-supervised, generate comparison graphs

Usage:
    python scripts/train_semi_supervised.py [--epochs N] [--batch-size N]
                                             [--confidence-threshold T]
                                             [--skip-phase1] [--skip-phase2]
"""

import sys
import os
import argparse
import time
import json
import numpy as np

# Force TensorFlow to initialize first
import tensorflow as tf
from tensorflow.keras.utils import to_categorical

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import (
    DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR,
    SEMI_SUPERVISED_EPOCHS, BATCH_SIZE, EARLY_STOPPING_PATIENCE,
    PSEUDO_LABEL_CONFIDENCE_THRESHOLD, PLOT_DPI
)
from src.data.dataset import make_tf_dataset
from src.models.xpookynet import (
    build_xpookynet_classifier, compile_classifier,
    build_xpookynet_regressor, compile_regressor
)
from src.models.callbacks import get_training_callbacks
from src.evaluation.evaluate import evaluate_classifier, evaluate_regressor
from src.evaluation.metrics import compute_classification_metrics
from src.quantum.entanglement import entanglement_of_formation, is_entangled_ppt
from src.visualization.plots import (
    plot_training_history, plot_confusion_matrix,
    plot_regression_scatter, plot_regression_error_distribution
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except Exception:
    plt.style.use('ggplot')


# ════════════════════════════════════════════════════════════════════════════
# Visualization helpers for semi-supervised comparison
# ════════════════════════════════════════════════════════════════════════════

def plot_comparison_accuracy(sup_history, semi_history, filepath):
    """Plot supervised vs semi-supervised training accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=PLOT_DPI)
    
    # Extract history dicts
    h_sup = sup_history.history if hasattr(sup_history, 'history') else sup_history
    h_semi = semi_history.history if hasattr(semi_history, 'history') else semi_history
    
    epochs_sup = range(1, len(h_sup['loss']) + 1)
    epochs_semi = range(1, len(h_semi['loss']) + 1)
    
    # Loss comparison
    ax1.plot(epochs_sup, h_sup['loss'], '-', label='Supervised Train', color='#1a73e8', linewidth=2)
    ax1.plot(epochs_sup, h_sup['val_loss'], '--', label='Supervised Val', color='#1a73e8', linewidth=1.5, alpha=0.7)
    ax1.plot(epochs_semi, h_semi['loss'], '-', label='Semi-Sup Train', color='#d93025', linewidth=2)
    ax1.plot(epochs_semi, h_semi['val_loss'], '--', label='Semi-Sup Val', color='#d93025', linewidth=1.5, alpha=0.7)
    ax1.set_title('Loss: Supervised vs Semi-Supervised', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epochs', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy comparison
    ax2.plot(epochs_sup, h_sup['accuracy'], '-', label='Supervised Train', color='#34a853', linewidth=2)
    ax2.plot(epochs_sup, h_sup['val_accuracy'], '--', label='Supervised Val', color='#34a853', linewidth=1.5, alpha=0.7)
    ax2.plot(epochs_semi, h_semi['accuracy'], '-', label='Semi-Sup Train', color='#ea4335', linewidth=2)
    ax2.plot(epochs_semi, h_semi['val_accuracy'], '--', label='Semi-Sup Val', color='#ea4335', linewidth=1.5, alpha=0.7)
    ax2.set_title('Accuracy: Supervised vs Semi-Supervised', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epochs', fontsize=11)
    ax2.set_ylabel('Accuracy', fontsize=11)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_confidence_distribution(confidences, filepath):
    """Plot the confidence distribution of pseudo-label predictions."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=PLOT_DPI)
    
    ax.hist(confidences, bins=50, color='#9334e6', edgecolor='white', alpha=0.8)
    ax.axvline(x=PSEUDO_LABEL_CONFIDENCE_THRESHOLD, color='#d93025', linestyle='--',
               linewidth=2, label=f'Threshold = {PSEUDO_LABEL_CONFIDENCE_THRESHOLD}')
    
    n_above = np.sum(confidences >= PSEUDO_LABEL_CONFIDENCE_THRESHOLD)
    n_total = len(confidences)
    ax.set_title(f'Pseudo-Label Confidence Distribution\n'
                 f'{n_above:,}/{n_total:,} ({n_above/n_total*100:.1f}%) above threshold',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Max Softmax Confidence', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_pseudo_label_accuracy(pseudo_labels, ground_truth_labels, filepath):
    """Plot the accuracy of pseudo-labels vs ground truth."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=PLOT_DPI)
    
    # Confusion-style bar chart
    correct = (pseudo_labels == ground_truth_labels)
    n_correct = np.sum(correct)
    n_wrong = len(correct) - n_correct
    accuracy = n_correct / len(correct) * 100
    
    bars = ax1.bar(['Correct', 'Incorrect'], [n_correct, n_wrong],
                   color=['#34a853', '#d93025'], edgecolor='white', width=0.5)
    ax1.set_title(f'Pseudo-Label Accuracy: {accuracy:.2f}%',
                  fontsize=13, fontweight='bold')
    ax1.set_ylabel('Number of Samples', fontsize=11)
    for bar, val in zip(bars, [n_correct, n_wrong]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + len(correct)*0.01,
                 f'{val:,}', ha='center', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Breakdown by class
    for cls, name, color in [(0, 'Separable', '#1a73e8'), (1, 'Entangled', '#f9ab00')]:
        mask = ground_truth_labels == cls
        if mask.sum() > 0:
            cls_acc = np.mean(pseudo_labels[mask] == ground_truth_labels[mask]) * 100
            ax2.bar(name, cls_acc, color=color, edgecolor='white', width=0.4)
            ax2.text(ax2.patches[-1].get_x() + ax2.patches[-1].get_width()/2,
                     cls_acc + 1, f'{cls_acc:.1f}%', ha='center', fontsize=11, fontweight='bold')
    
    ax2.set_title('Pseudo-Label Accuracy by Class', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_comparison_confusion_matrices(sup_cm, semi_cm, filepath):
    """Plot side-by-side confusion matrices for supervised vs semi-supervised."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=PLOT_DPI)
    class_names = ["Separable", "Entangled"]
    
    for ax, cm, title in [(ax1, np.array(sup_cm), "Supervised Only"),
                          (ax2, np.array(semi_cm), "Semi-Supervised")]:
        cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        labels = []
        for i in range(cm.shape[0]):
            row = []
            for j in range(cm.shape[1]):
                row.append(f"{cm[i,j]:,}\n({cm_perc[i,j]*100:.1f}%)")
            labels.append(row)
        
        sns.heatmap(cm_perc, annot=np.array(labels), fmt="", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names,
                    ax=ax, cbar=True, square=True)
        ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label', fontsize=10)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_comparison_regression(sup_y_true, sup_y_pred, semi_y_true, semi_y_pred, filepath):
    """Plot side-by-side regression scatter for supervised vs semi-supervised."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=PLOT_DPI)
    
    for ax, yt, yp, title in [(ax1, sup_y_true, sup_y_pred, "Supervised Only"),
                               (ax2, semi_y_true, semi_y_pred, "Semi-Supervised")]:
        ax.scatter(yt, yp, alpha=0.3, color='#9334e6', edgecolors='none', s=10)
        ax.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('Actual EoF', fontsize=10)
        ax.set_ylabel('Predicted EoF', fontsize=10)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=True)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_dataset_composition(n_labeled, n_pseudo, n_rejected, filepath):
    """Plot pie chart of final dataset composition."""
    fig, ax = plt.subplots(figsize=(7, 7), dpi=PLOT_DPI)
    
    sizes = [n_labeled, n_pseudo, n_rejected]
    labels = [f'Labeled\n{n_labeled:,}', f'Pseudo-Labeled\n(accepted)\n{n_pseudo:,}',
              f'Rejected\n(low confidence)\n{n_rejected:,}']
    colors = ['#1a73e8', '#34a853', '#ea4335']
    explode = (0, 0.05, 0)
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors,
                                       explode=explode, autopct='%1.1f%%',
                                       shadow=True, startangle=140,
                                       textprops={'fontsize': 10})
    for autotext in autotexts:
        autotext.set_fontweight('bold')
    
    ax.set_title('Semi-Supervised Dataset Composition', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_summary_table(sup_metrics, semi_metrics, filepath):
    """Plot a summary comparison table as a figure."""
    fig, ax = plt.subplots(figsize=(10, 4), dpi=PLOT_DPI)
    ax.axis('off')
    
    metrics = ['Accuracy', 'MCC', 'FNR', 'Precision', 'Recall', 'F1']
    sup_vals = [sup_metrics.get(m.lower(), sup_metrics.get(m.lower().replace(' ', '_'), '-'))
                for m in metrics]
    semi_vals = [semi_metrics.get(m.lower(), semi_metrics.get(m.lower().replace(' ', '_'), '-'))
                 for m in metrics]
    
    # Format values
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)
    
    table_data = []
    for m, sv, smv in zip(metrics, sup_vals, semi_vals):
        delta = ""
        if isinstance(sv, (int, float)) and isinstance(smv, (int, float)):
            d = smv - sv
            delta = f"+{d:.4f}" if d >= 0 else f"{d:.4f}"
        table_data.append([m, fmt(sv), fmt(smv), delta])
    
    table = ax.table(
        cellText=table_data,
        colLabels=['Metric', 'Supervised', 'Semi-Supervised', 'Δ Change'],
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    
    # Style header
    for j in range(4):
        table[(0, j)].set_facecolor('#1a73e8')
        table[(0, j)].set_text_props(color='white', fontweight='bold')
    
    # Color deltas
    for i, row in enumerate(table_data):
        if row[3] and row[3].startswith('+'):
            table[(i+1, 3)].set_text_props(color='#34a853', fontweight='bold')
        elif row[3] and row[3].startswith('-'):
            table[(i+1, 3)].set_text_props(color='#d93025', fontweight='bold')
    
    ax.set_title('Supervised vs Semi-Supervised: Metrics Comparison',
                 fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    plt.close(fig)
    print(f"  Saved: {filepath}")


# ════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Semi-supervised training pipeline for XpookyNet"
    )
    parser.add_argument("--epochs", type=int, default=SEMI_SUPERVISED_EPOCHS,
                        help="Training epochs per phase")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--confidence-threshold", type=float,
                        default=PSEUDO_LABEL_CONFIDENCE_THRESHOLD,
                        help="Pseudo-label confidence threshold")
    parser.add_argument("--skip-phase1", action="store_true",
                        help="Skip Phase 1 (load pre-trained supervised model)")
    parser.add_argument("--skip-regression", action="store_true",
                        help="Skip regression training")
    args = parser.parse_args()
    
    # ──────── Load dataset ────────
    dataset_path = os.path.join(DATA_DIR, "two_qubit", "dataset_million.npz")
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        print("Run 'python scripts/generate_million_dataset.py' first.")
        sys.exit(1)
    
    print("=" * 80)
    print("XpookyNet — Semi-Supervised Training Pipeline")
    print("=" * 80)
    print(f"  Dataset:              {dataset_path}")
    print(f"  Epochs per phase:     {args.epochs}")
    print(f"  Batch size:           {args.batch_size}")
    print(f"  Confidence threshold: {args.confidence_threshold}")
    print("=" * 80)
    
    print("\n[0/8] Loading dataset...")
    data = np.load(dataset_path, allow_pickle=False)
    dataset = {key: data[key] for key in data.files}
    
    X_train = dataset['X_train']
    y_train = dataset['y_train']
    X_val = dataset['X_val']
    y_val = dataset['y_val']
    X_test = dataset['X_test']
    y_test = dataset['y_test']
    X_unlabeled = dataset['X_unlabeled']
    
    print(f"  Labeled train:  {len(X_train):,} samples")
    print(f"  Labeled val:    {len(X_val):,} samples")
    print(f"  Labeled test:   {len(X_test):,} samples")
    print(f"  Unlabeled:      {len(X_unlabeled):,} samples")
    print(f"  Input shape:    {X_train.shape[1:]}")
    
    input_shape = X_train.shape[1:]
    
    # ════════════════════════════════════════════════════════════════════════
    # PHASE 1: Supervised Training on 500K Labeled Data
    # ════════════════════════════════════════════════════════════════════════
    
    sup_cls_path = os.path.join(MODELS_DIR, "semi_sup_phase1_classifier.keras")
    sup_reg_path = os.path.join(MODELS_DIR, "semi_sup_phase1_regressor.keras")
    
    if args.skip_phase1 and os.path.exists(sup_cls_path):
        print(f"\n[Phase 1] Loading pre-trained supervised classifier from {sup_cls_path}...")
        sup_classifier = tf.keras.models.load_model(sup_cls_path)
        sup_cls_history = None  # No history available
    else:
        print("\n" + "═" * 80)
        print("PHASE 1: Supervised Training (500K Labeled)")
        print("═" * 80)
        
        # ── Classification ──
        print(f"\n[1/8] Training supervised classifier for {args.epochs} epochs...")
        y_train_cat = to_categorical(y_train, num_classes=2)
        y_val_cat = to_categorical(y_val, num_classes=2)
        
        sup_classifier = build_xpookynet_classifier(input_shape, num_classes=2)
        compile_classifier(sup_classifier, num_classes=2)
        
        train_ds = make_tf_dataset(X_train, y_train_cat, batch_size=args.batch_size, shuffle=True)
        val_ds = make_tf_dataset(X_val, y_val_cat, batch_size=args.batch_size, shuffle=False)
        
        callbacks = get_training_callbacks(sup_cls_path, patience=EARLY_STOPPING_PATIENCE)
        
        start = time.time()
        sup_cls_history = sup_classifier.fit(
            train_ds, validation_data=val_ds,
            epochs=args.epochs, callbacks=callbacks, verbose=1
        )
        print(f"  Classifier training time: {time.time()-start:.1f}s")
        sup_classifier.save(sup_cls_path)
        
        # Plot Phase 1 history
        plot_training_history(
            sup_cls_history,
            os.path.join(FIGURES_DIR, "semi_sup_phase1_cls_history.png")
        )
    
    # ── Evaluate supervised classifier ──
    print(f"\n[2/8] Evaluating supervised classifier on test set...")
    sup_cls_results = evaluate_classifier(
        sup_classifier, X_test, y_test,
        class_names=["Separable", "Entangled"]
    )
    print(f"  Supervised Accuracy: {sup_cls_results['accuracy']:.4f}")
    print(f"  Supervised MCC:     {sup_cls_results['mcc']:.4f}")
    print(f"  Supervised FNR:     {sup_cls_results['fnr']:.4f}")
    
    # Phase 1 confusion matrix
    plot_confusion_matrix(
        sup_cls_results['confusion_matrix'],
        ["Separable", "Entangled"],
        "Phase 1: Supervised Classification (500K Labeled)",
        os.path.join(FIGURES_DIR, "semi_sup_phase1_confusion.png")
    )
    
    # ── Supervised Regression ──
    sup_reg_results = None
    sup_regressor = None
    if not args.skip_regression and 'eof_train' in dataset:
        print(f"\n[3/8] Training supervised regressor...")
        eof_train = dataset['eof_train']
        eof_val = dataset['eof_val']
        eof_test = dataset['eof_test']
        
        # Filter to entangled states only
        train_mask = eof_train > 1e-4
        X_train_reg = X_train[train_mask]
        y_train_reg = eof_train[train_mask]
        
        val_mask = eof_val > 1e-4
        X_val_reg = X_val[val_mask]
        y_val_reg = eof_val[val_mask]
        
        test_mask = eof_test > 1e-4
        X_test_reg = X_test[test_mask]
        y_test_reg = eof_test[test_mask]
        
        print(f"  Regression train: {len(y_train_reg):,} entangled states")
        print(f"  Regression val:   {len(y_val_reg):,} entangled states")
        print(f"  Regression test:  {len(y_test_reg):,} entangled states")
        
        sup_regressor = build_xpookynet_regressor(input_shape)
        compile_regressor(sup_regressor)
        
        reg_train_ds = make_tf_dataset(X_train_reg, y_train_reg, batch_size=args.batch_size, shuffle=True)
        reg_val_ds = make_tf_dataset(X_val_reg, y_val_reg, batch_size=args.batch_size, shuffle=False)
        
        reg_callbacks = get_training_callbacks(sup_reg_path, patience=EARLY_STOPPING_PATIENCE)
        
        start = time.time()
        sup_reg_history = sup_regressor.fit(
            reg_train_ds, validation_data=reg_val_ds,
            epochs=args.epochs, callbacks=reg_callbacks, verbose=1
        )
        print(f"  Regressor training time: {time.time()-start:.1f}s")
        sup_regressor.save(sup_reg_path)
        
        # Evaluate
        sup_reg_results = evaluate_regressor(sup_regressor, X_test_reg, y_test_reg)
        print(f"  Supervised MAE: {sup_reg_results['mae']:.6f}")
        print(f"  Supervised MSE: {sup_reg_results['mse']:.6f}")
        print(f"  Supervised R²:  {sup_reg_results['r2']:.4f}")
        
        plot_training_history(
            sup_reg_history,
            os.path.join(FIGURES_DIR, "semi_sup_phase1_reg_history.png")
        )
    else:
        print("\n[3/8] Skipping regression (no EoF data or --skip-regression)")
    
    # ════════════════════════════════════════════════════════════════════════
    # PHASE 2: Pseudo-Labeling & Semi-Supervised Retraining
    # ════════════════════════════════════════════════════════════════════════
    
    print("\n" + "═" * 80)
    print("PHASE 2: Pseudo-Labeling Unlabeled Data")
    print("═" * 80)
    
    # ── Predict on unlabeled data ──
    print(f"\n[4/8] Predicting labels for {len(X_unlabeled):,} unlabeled samples...")
    start = time.time()
    pseudo_probs = sup_classifier.predict(X_unlabeled, batch_size=512, verbose=1)
    predict_time = time.time() - start
    print(f"  Prediction time: {predict_time:.1f}s")
    
    pseudo_labels = np.argmax(pseudo_probs, axis=1)
    pseudo_confidences = np.max(pseudo_probs, axis=1)
    
    print(f"  Predicted entangled: {np.sum(pseudo_labels == 1):,}")
    print(f"  Predicted separable: {np.sum(pseudo_labels == 0):,}")
    print(f"  Mean confidence: {pseudo_confidences.mean():.4f}")
    print(f"  Median confidence: {np.median(pseudo_confidences):.4f}")
    
    # ── Plot confidence distribution ──
    plot_confidence_distribution(
        pseudo_confidences,
        os.path.join(FIGURES_DIR, "semi_sup_confidence_distribution.png")
    )
    
    # ── Filter by confidence threshold ──
    threshold = args.confidence_threshold
    high_conf_mask = pseudo_confidences >= threshold
    n_accepted = np.sum(high_conf_mask)
    n_rejected = len(high_conf_mask) - n_accepted
    
    print(f"\n  Confidence threshold: {threshold}")
    print(f"  Accepted (high confidence): {n_accepted:,} ({n_accepted/len(high_conf_mask)*100:.1f}%)")
    print(f"  Rejected (low confidence):  {n_rejected:,} ({n_rejected/len(high_conf_mask)*100:.1f}%)")
    
    X_pseudo = X_unlabeled[high_conf_mask]
    y_pseudo = pseudo_labels[high_conf_mask]
    
    print(f"  Pseudo-labeled entangled: {np.sum(y_pseudo == 1):,}")
    print(f"  Pseudo-labeled separable: {np.sum(y_pseudo == 0):,}")
    
    # ── Compute ground truth for pseudo-labeled samples (for comparison) ──
    print(f"\n[5/8] Computing ground-truth for pseudo-labeled samples (for comparison)...")
    
    if 'rho_unlabeled' in dataset:
        rho_unlabeled = dataset['rho_unlabeled']
        rho_pseudo = rho_unlabeled[high_conf_mask]
        
        ground_truth_labels = np.zeros(len(rho_pseudo), dtype=int)
        ground_truth_eofs = np.zeros(len(rho_pseudo), dtype=float)
        
        report_interval = max(1, len(rho_pseudo) // 20)
        start = time.time()
        for i, rho in enumerate(rho_pseudo):
            eof = entanglement_of_formation(rho)
            ground_truth_eofs[i] = eof
            ground_truth_labels[i] = 1 if eof > 1e-4 else 0
            
            if (i + 1) % report_interval == 0:
                print(f"    Progress: {i+1:,}/{len(rho_pseudo):,} ({(i+1)/len(rho_pseudo)*100:.1f}%)")
        
        gt_time = time.time() - start
        print(f"  Ground-truth computation time: {gt_time:.1f}s")
        
        # Compare pseudo-labels to ground truth
        pseudo_accuracy = np.mean(y_pseudo == ground_truth_labels)
        print(f"\n  *** Pseudo-Label Accuracy vs Ground Truth: {pseudo_accuracy*100:.2f}% ***")
        print(f"  Correctly labeled: {np.sum(y_pseudo == ground_truth_labels):,}")
        print(f"  Incorrectly labeled: {np.sum(y_pseudo != ground_truth_labels):,}")
        
        # Plot pseudo-label accuracy
        plot_pseudo_label_accuracy(
            y_pseudo, ground_truth_labels,
            os.path.join(FIGURES_DIR, "semi_sup_pseudo_label_accuracy.png")
        )
    else:
        print("  (Raw density matrices not available for ground-truth comparison)")
        ground_truth_labels = None
    
    # ── Dataset composition ──
    plot_dataset_composition(
        len(X_train), n_accepted, n_rejected,
        os.path.join(FIGURES_DIR, "semi_sup_dataset_composition.png")
    )
    
    # ── Combine labeled + pseudo-labeled data ──
    print(f"\n[6/8] Combining labeled + pseudo-labeled data and retraining...")
    X_combined = np.concatenate([X_train, X_pseudo], axis=0)
    y_combined = np.concatenate([y_train, y_pseudo], axis=0)
    
    print(f"  Combined training set: {len(X_combined):,} samples")
    print(f"    Original labeled:    {len(X_train):,}")
    print(f"    Pseudo-labeled:      {len(X_pseudo):,}")
    print(f"    Entangled: {np.sum(y_combined == 1):,}")
    print(f"    Separable: {np.sum(y_combined == 0):,}")
    
    # ── Retrain classifier on combined data ──
    y_combined_cat = to_categorical(y_combined, num_classes=2)
    y_val_cat = to_categorical(y_val, num_classes=2)
    
    semi_classifier = build_xpookynet_classifier(input_shape, num_classes=2)
    compile_classifier(semi_classifier, num_classes=2)
    
    combined_train_ds = make_tf_dataset(X_combined, y_combined_cat, batch_size=args.batch_size, shuffle=True)
    val_ds = make_tf_dataset(X_val, y_val_cat, batch_size=args.batch_size, shuffle=False)
    
    semi_cls_path = os.path.join(MODELS_DIR, "semi_supervised_classifier.keras")
    callbacks = get_training_callbacks(semi_cls_path, patience=EARLY_STOPPING_PATIENCE)
    
    start = time.time()
    semi_cls_history = semi_classifier.fit(
        combined_train_ds, validation_data=val_ds,
        epochs=args.epochs, callbacks=callbacks, verbose=1
    )
    semi_train_time = time.time() - start
    print(f"  Semi-supervised training time: {semi_train_time:.1f}s")
    semi_classifier.save(semi_cls_path)
    
    plot_training_history(
        semi_cls_history,
        os.path.join(FIGURES_DIR, "semi_sup_phase2_cls_history.png")
    )
    
    # ── Semi-supervised regression ──
    semi_reg_results = None
    if not args.skip_regression and 'eof_train' in dataset and ground_truth_labels is not None:
        print(f"\n  Training semi-supervised regressor...")
        
        # For pseudo-labeled entangled samples, use ground-truth EoF
        pseudo_ent_mask = (y_pseudo == 1) & (ground_truth_eofs > 1e-4)
        
        # Combine labeled entangled + pseudo-labeled entangled
        eof_train = dataset['eof_train']
        train_ent_mask = eof_train > 1e-4
        
        X_reg_combined = np.concatenate([
            X_train[train_ent_mask],
            X_pseudo[pseudo_ent_mask]
        ], axis=0)
        y_reg_combined = np.concatenate([
            eof_train[train_ent_mask],
            ground_truth_eofs[pseudo_ent_mask]
        ], axis=0)
        
        print(f"  Combined regression train: {len(y_reg_combined):,} samples")
        
        semi_regressor = build_xpookynet_regressor(input_shape)
        compile_regressor(semi_regressor)
        
        eof_val = dataset['eof_val']
        val_ent_mask = eof_val > 1e-4
        X_val_reg = X_val[val_ent_mask]
        y_val_reg = eof_val[val_ent_mask]
        
        reg_train_ds = make_tf_dataset(X_reg_combined, y_reg_combined, batch_size=args.batch_size, shuffle=True)
        reg_val_ds = make_tf_dataset(X_val_reg, y_val_reg, batch_size=args.batch_size, shuffle=False)
        
        semi_reg_path = os.path.join(MODELS_DIR, "semi_supervised_regressor.keras")
        reg_callbacks = get_training_callbacks(semi_reg_path, patience=EARLY_STOPPING_PATIENCE)
        
        start = time.time()
        semi_reg_history = semi_regressor.fit(
            reg_train_ds, validation_data=reg_val_ds,
            epochs=args.epochs, callbacks=reg_callbacks, verbose=1
        )
        print(f"  Semi-supervised regression training time: {time.time()-start:.1f}s")
        semi_regressor.save(semi_reg_path)
        
        eof_test = dataset['eof_test']
        test_ent_mask = eof_test > 1e-4
        semi_reg_results = evaluate_regressor(
            semi_regressor, X_test[test_ent_mask], eof_test[test_ent_mask]
        )
        print(f"  Semi-Supervised MAE: {semi_reg_results['mae']:.6f}")
        print(f"  Semi-Supervised MSE: {semi_reg_results['mse']:.6f}")
        print(f"  Semi-Supervised R²:  {semi_reg_results['r2']:.4f}")
        
        plot_training_history(
            semi_reg_history,
            os.path.join(FIGURES_DIR, "semi_sup_phase2_reg_history.png")
        )
    
    # ════════════════════════════════════════════════════════════════════════
    # PHASE 3: Comparison & Analysis
    # ════════════════════════════════════════════════════════════════════════
    
    print("\n" + "═" * 80)
    print("PHASE 3: Comparison & Analysis")
    print("═" * 80)
    
    # ── Evaluate semi-supervised classifier ──
    print(f"\n[7/8] Evaluating semi-supervised classifier on test set...")
    semi_cls_results = evaluate_classifier(
        semi_classifier, X_test, y_test,
        class_names=["Separable", "Entangled"]
    )
    print(f"  Semi-Supervised Accuracy: {semi_cls_results['accuracy']:.4f}")
    print(f"  Semi-Supervised MCC:     {semi_cls_results['mcc']:.4f}")
    print(f"  Semi-Supervised FNR:     {semi_cls_results['fnr']:.4f}")
    
    # ── Generate all comparison plots ──
    print(f"\n[8/8] Generating comparison plots...")
    
    # 1. Side-by-side confusion matrices
    plot_comparison_confusion_matrices(
        sup_cls_results['confusion_matrix'],
        semi_cls_results['confusion_matrix'],
        os.path.join(FIGURES_DIR, "semi_sup_comparison_confusion.png")
    )
    
    # 2. Training history comparison (if both histories available)
    if sup_cls_history is not None:
        plot_comparison_accuracy(
            sup_cls_history, semi_cls_history,
            os.path.join(FIGURES_DIR, "semi_sup_comparison_accuracy.png")
        )
    
    # 3. Regression comparison
    if sup_reg_results is not None and semi_reg_results is not None:
        eof_test = dataset['eof_test']
        test_ent_mask = eof_test > 1e-4
        
        plot_comparison_regression(
            eof_test[test_ent_mask], np.array(sup_reg_results['predictions']),
            eof_test[test_ent_mask], np.array(semi_reg_results['predictions']),
            os.path.join(FIGURES_DIR, "semi_sup_comparison_regression.png")
        )
    
    # 4. Summary metrics table
    plot_summary_table(
        sup_cls_results, semi_cls_results,
        os.path.join(FIGURES_DIR, "semi_sup_metrics_comparison.png")
    )
    
    # ── Print final summary ──
    print("\n" + "═" * 80)
    print("FINAL RESULTS SUMMARY")
    print("═" * 80)
    print(f"\n{'Metric':<25} {'Supervised':<18} {'Semi-Supervised':<18} {'Δ Change':<15}")
    print("─" * 76)
    
    for metric in ['accuracy', 'mcc', 'fnr', 'precision', 'recall', 'f1']:
        sv = sup_cls_results.get(metric, '-')
        smv = semi_cls_results.get(metric, '-')
        if isinstance(sv, float) and isinstance(smv, float):
            delta = smv - sv
            sign = "+" if delta >= 0 else ""
            print(f"  {metric:<23} {sv:<18.4f} {smv:<18.4f} {sign}{delta:.4f}")
        else:
            print(f"  {metric:<23} {sv!s:<18} {smv!s:<18}")
    
    if sup_reg_results and semi_reg_results:
        print(f"\n  {'Regression Metric':<23} {'Supervised':<18} {'Semi-Supervised':<18}")
        print("  " + "─" * 72)
        for metric in ['mae', 'mse', 'r2']:
            sv = sup_reg_results.get(metric, '-')
            smv = semi_reg_results.get(metric, '-')
            if isinstance(sv, float) and isinstance(smv, float):
                delta = smv - sv
                sign = "+" if delta >= 0 else ""
                print(f"  {metric.upper():<23} {sv:<18.6f} {smv:<18.6f} {sign}{delta:.6f}")
    
    # Save results to JSON
    results = {
        'supervised_classification': {k: v for k, v in sup_cls_results.items()
                                       if k not in ['predictions_prob', 'predictions_label']},
        'semi_supervised_classification': {k: v for k, v in semi_cls_results.items()
                                            if k not in ['predictions_prob', 'predictions_label']},
        'pseudo_label_stats': {
            'total_unlabeled': len(X_unlabeled),
            'accepted': int(n_accepted),
            'rejected': int(n_rejected),
            'confidence_threshold': threshold,
            'pseudo_accuracy': float(pseudo_accuracy) if ground_truth_labels is not None else None,
        }
    }
    if sup_reg_results:
        results['supervised_regression'] = {k: v for k, v in sup_reg_results.items() if k != 'predictions'}
    if semi_reg_results:
        results['semi_supervised_regression'] = {k: v for k, v in semi_reg_results.items() if k != 'predictions'}
    
    results_path = os.path.join(RESULTS_DIR, "metrics", "semi_supervised_results.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")
    
    print(f"\n  All figures saved to: {FIGURES_DIR}")
    print(f"  Models saved to: {MODELS_DIR}")
    print("═" * 80)
    print("Pipeline complete!")
    print("═" * 80)


if __name__ == "__main__":
    main()
