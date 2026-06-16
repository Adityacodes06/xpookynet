import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# project config
sys.path.insert(0, "/Users/vartikasrivastava/Documents/xpookynet")
from configs.config import PLOT_DPI, PLOT_STYLE, COLORMAP, FIG_SIZE_SMALL, FIG_SIZE_MEDIUM, FIG_SIZE_LARGE

# Apply matplotlib styling
try:
    plt.style.use(PLOT_STYLE)
except Exception:
    plt.style.use('ggplot')

def plot_confusion_matrix(cm: np.ndarray, class_names: list, title: str, filepath: str) -> plt.Figure:
    """
    Plots a confusion matrix as a beautiful seaborn heatmap.
    """
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=FIG_SIZE_SMALL, dpi=PLOT_DPI)
    
    # Calculate percentages
    cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Format annotations: "count\n(percentage%)"
    labels = []
    for i in range(cm.shape[0]):
        row = []
        for j in range(cm.shape[1]):
            val = cm[i, j]
            perc = cm_perc[i, j] * 100
            row.append(f"{val}\n({perc:.1f}%)")
        labels.append(row)
    labels = np.array(labels)
    
    sns.heatmap(
        cm_perc, 
        annot=labels, 
        fmt="", 
        cmap="Blues", 
        xticklabels=class_names, 
        yticklabels=class_names,
        ax=ax,
        cbar=True,
        square=True
    )
    
    ax.set_title(title, fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Predicted Label', fontsize=10, labelpad=10)
    ax.set_ylabel('True Label', fontsize=10, labelpad=10)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_training_history(history, filepath: str) -> plt.Figure:
    """
    Plots training loss and accuracy curves side-by-side.
    """
    # Extract data from history object or dictionary
    h_dict = history.history if hasattr(history, 'history') else history
    
    epochs = range(1, len(h_dict['loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_SIZE_MEDIUM, dpi=PLOT_DPI)
    
    # 1. Loss plot
    ax1.plot(epochs, h_dict['loss'], 'o-', label='Train Loss', color='#1a73e8', linewidth=1.5, markersize=4)
    if 'val_loss' in h_dict:
        ax1.plot(epochs, h_dict['val_loss'], 's--', label='Val Loss', color='#d93025', linewidth=1.5, markersize=4)
    ax1.set_title('Model Loss', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epochs', fontsize=10)
    ax1.set_ylabel('Loss', fontsize=10)
    ax1.legend(frameon=True)
    
    # 2. Accuracy or MAE plot
    if 'accuracy' in h_dict:
        metric_name = 'accuracy'
        val_metric_name = 'val_accuracy'
        title = 'Model Accuracy'
        ylabel = 'Accuracy'
        color_train, color_val = '#34a853', '#ea4335'
    elif 'mae' in h_dict:
        metric_name = 'mae'
        val_metric_name = 'val_mae'
        title = 'Model MAE'
        ylabel = 'Mean Absolute Error'
        color_train, color_val = '#f9ab00', '#ea4335'
    else:
        # Fallback to whatever first non-loss key is
        keys = [k for k in h_dict.keys() if 'loss' not in k]
        metric_name = keys[0] if keys else None
        val_metric_name = 'val_' + metric_name if metric_name else None
        title = f'Model {metric_name}'
        ylabel = metric_name
        color_train, color_val = '#9334e6', '#ea4335'
        
    if metric_name:
        ax2.plot(epochs, h_dict[metric_name], 'o-', label=f'Train {ylabel}', color=color_train, linewidth=1.5, markersize=4)
        if val_metric_name in h_dict:
            ax2.plot(epochs, h_dict[val_metric_name], 's--', label=f'Val {ylabel}', color=color_val, linewidth=1.5, markersize=4)
        ax2.set_title(title, fontsize=12, fontweight='bold')
        ax2.set_xlabel('Epochs', fontsize=10)
        ax2.set_ylabel(ylabel, fontsize=10)
        ax2.legend(frameon=True)
        
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_accuracy_vs_noise(results: dict, filepath: str) -> plt.Figure:
    """
    Plots classification accuracy vs noise parameter.
    
    Args:
        results: Dict mapping noise_type -> dict of (param -> metrics_dict).
        filepath: Save path.
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SMALL, dpi=PLOT_DPI)
    
    colors = {'depolarizing': '#1a73e8', 'amplitude_damping': '#d93025', 'phase_damping': '#f9ab00'}
    markers = {'depolarizing': 'o', 'amplitude_damping': 's', 'phase_damping': '^'}
    
    for noise_type, data in results.items():
        params = sorted(data.keys())
        accs = [data[p]['accuracy'] for p in params]
        
        ax.plot(
            params, 
            accs, 
            marker=markers.get(noise_type, 'o'), 
            linestyle='-', 
            linewidth=2,
            color=colors.get(noise_type),
            label=noise_type.replace('_', ' ').title()
        )
        
    ax.set_title('Model Robustness under Physical Noise', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Noise Parameter (p / gamma / lambda)', fontsize=10)
    ax.set_ylabel('Classification Accuracy', fontsize=10)
    ax.set_ylim(0.4, 1.05)
    ax.legend(frameon=True)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_mcc_vs_noise(results: dict, filepath: str) -> plt.Figure:
    """
    Plots MCC (Matthews Correlation Coefficient) vs noise parameter.
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SMALL, dpi=PLOT_DPI)
    
    colors = {'depolarizing': '#1a73e8', 'amplitude_damping': '#d93025', 'phase_damping': '#f9ab00'}
    markers = {'depolarizing': 'o', 'amplitude_damping': 's', 'phase_damping': '^'}
    
    for noise_type, data in results.items():
        params = sorted(data.keys())
        mccs = [data[p]['mcc'] for p in params]
        
        ax.plot(
            params, 
            mccs, 
            marker=markers.get(noise_type, 'o'), 
            linestyle='-', 
            linewidth=2,
            color=colors.get(noise_type),
            label=noise_type.replace('_', ' ').title()
        )
        
    ax.set_title('MCC Performance Degradation', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Noise Parameter', fontsize=10)
    ax.set_ylabel('Matthews Correlation Coefficient (MCC)', fontsize=10)
    ax.set_ylim(-0.1, 1.05)
    ax.legend(frameon=True)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_purity_degradation(results: dict, filepath: str) -> plt.Figure:
    """
    Plots accuracy vs purity levels.
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SMALL, dpi=PLOT_DPI)
    
    colors = {'depolarizing': '#1a73e8', 'amplitude_damping': '#d93025', 'phase_damping': '#f9ab00'}
    markers = {'depolarizing': 'o', 'amplitude_damping': 's', 'phase_damping': '^'}
    
    for noise_type, data in results.items():
        sorted_params = sorted(data.keys())
        purities = [data[p]['purity'] for p in sorted_params]
        accs = [data[p]['accuracy'] for p in sorted_params]
        
        # Sort by purity
        sorted_indices = np.argsort(purities)
        purities = np.array(purities)[sorted_indices]
        accs = np.array(accs)[sorted_indices]
        
        ax.plot(
            purities, 
            accs, 
            marker=markers.get(noise_type, 'o'), 
            linestyle='-', 
            linewidth=2,
            color=colors.get(noise_type),
            label=noise_type.replace('_', ' ').title()
        )
        
    # Mark standard paper purity levels
    paper_purities = [1.0, 0.83, 0.56, 0.37]
    for p in paper_purities:
        ax.axvline(x=p, color='#c5221f', linestyle=':', alpha=0.5)
        ax.text(p + 0.01, 0.45, f"purity={p}", rotation=90, fontsize=8, color='#c5221f')
            
    ax.set_title('Entanglement Classification vs State Purity', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Quantum State Purity Tr(rho^2)', fontsize=10)
    ax.set_ylabel('Accuracy', fontsize=10)
    ax.set_xlim(0.2, 1.05)
    ax.set_ylim(0.4, 1.05)
    ax.legend(frameon=True)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_eof_distribution(eof_values: np.ndarray, labels: np.ndarray, filepath: str) -> plt.Figure:
    """
    Plots the distribution of Entanglement of Formation values.
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SMALL, dpi=PLOT_DPI)
    
    # We plot separable vs entangled
    entangled_eof = eof_values[labels == 1]
    
    sns.histplot(entangled_eof, bins=30, kde=True, color='#9334e6', ax=ax, label='Entangled States')
    
    ax.set_title('Distribution of Entanglement of Formation (EoF)', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('EoF Value', fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.set_xlim(-0.05, 1.05)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_density_matrix_heatmap(rho: np.ndarray, title: str, filepath: str) -> plt.Figure:
    """
    Plots the real and imaginary parts of a density matrix side by side.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_SIZE_MEDIUM, dpi=PLOT_DPI)
    
    # Compute real and imaginary parts
    real_part = np.real(rho)
    imag_part = np.imag(rho)
    
    # Plot real part
    sns.heatmap(real_part, annot=True, fmt=".3f", cmap="viridis", ax=ax1, cbar=False, square=True)
    ax1.set_title("Real Part: Re(rho)", fontsize=11, fontweight='semibold')
    
    # Plot imaginary part
    sns.heatmap(imag_part, annot=True, fmt=".3f", cmap="coolwarm", ax=ax2, cbar=False, square=True)
    ax2.set_title("Imaginary Part: Im(rho)", fontsize=11, fontweight='semibold')
    
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_accuracy_vs_measurements(results: dict, filepath: str) -> plt.Figure:
    """
    Plots accuracy vs measurement counts for incomplete tomography.
    
    Args:
        results: Dict mapping measurement count -> accuracy or dict containing 'n_measurements' and 'accuracy' lists.
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SMALL, dpi=PLOT_DPI)
    
    if 'n_measurements' in results and 'accuracy' in results:
        counts = results['n_measurements']
        accs = results['accuracy']
    else:
        counts = sorted(results.keys())
        accs = [results[c] for c in counts]
    
    ax.plot(counts, accs, 'o-', color='#1a73e8', linewidth=2.5, markersize=8)
    
    ax.set_title('Tomography completeness vs CNN Accuracy', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Number of Measured Pauli Operators (max 15)', fontsize=10)
    ax.set_ylabel('Entanglement Detection Accuracy', fontsize=10)
    ax.set_xlim(2, 16)
    ax.set_ylim(0.4, 1.05)
    ax.set_xticks(counts)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_regression_scatter(y_true: np.ndarray, y_pred: np.ndarray, filepath: str) -> plt.Figure:
    """
    Plots actual vs predicted EoF values.
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SMALL, dpi=PLOT_DPI)
    
    y_true = np.squeeze(y_true)
    y_pred = np.squeeze(y_pred)
    
    ax.scatter(y_true, y_pred, alpha=0.4, color='#9334e6', edgecolors='none', s=15)
    
    # Diagonal line
    ax.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_title('Predicted vs Actual Entanglement of Formation (EoF)', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Actual EoF', fontsize=10)
    ax.set_ylabel('Predicted EoF', fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=True)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig

def plot_regression_error_distribution(y_true: np.ndarray, y_pred: np.ndarray, filepath: str) -> plt.Figure:
    """
    Plots the distribution of prediction errors.
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SMALL, dpi=PLOT_DPI)
    
    y_true = np.squeeze(y_true)
    y_pred = np.squeeze(y_pred)
    errors = y_true - y_pred
    
    sns.histplot(errors, bins=30, kde=True, color='#d93025', ax=ax)
    
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.7)
    
    ax.set_title('EoF Prediction Error Distribution', fontsize=12, fontweight='bold', pad=15)
    ax.set_xlabel('Prediction Error (Actual - Predicted)', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=PLOT_DPI)
    return fig
