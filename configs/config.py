"""
XpookyNet Configuration
========================
Central configuration for all hyperparameters, paths, and experimental settings.
Follows the exact specifications from the paper:
  "XpookyNet: Advancement in Quantum System Analysis through Convolutional Neural
   Networks for Detection of Entanglement" (Kookani et al., 2024)
"""

import os

# ──────────────────────────────────────────────────────────────────────────────
# Project Paths
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")

# Create directories if they don't exist
for d in [DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, METRICS_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Two-Qubit Dataset
# ──────────────────────────────────────────────────────────────────────────────
TWO_QUBIT_SAMPLES = 500_000          # Per class (entangled/separable)
TWO_QUBIT_SAMPLES_QUICK = 5_000      # Quick mode for development
TWO_QUBIT_DIM = 4                    # Hilbert space dimension = 2^2
TWO_QUBIT_TENSOR_SHAPE = (4, 4, 2)   # (real, imag) channels

# ──────────────────────────────────────────────────────────────────────────────
# Three-Qubit Dataset
# ──────────────────────────────────────────────────────────────────────────────
THREE_QUBIT_SAMPLES = 50_000          # Per class (5 classes)
THREE_QUBIT_SAMPLES_QUICK = 2_000     # Quick mode
THREE_QUBIT_DIM = 8                   # Hilbert space dimension = 2^3
THREE_QUBIT_TENSOR_SHAPE = (8, 8, 2)
THREE_QUBIT_NUM_CLASSES = 5
THREE_QUBIT_CLASS_NAMES = [
    "Fully Separable",
    "AB|C (Partial)",
    "A|BC (Partial)",
    "AC|B (Partial)",
    "Fully Entangled (ABC)",
]

# ──────────────────────────────────────────────────────────────────────────────
# Semi-Supervised Learning (1M Dataset)
# ──────────────────────────────────────────────────────────────────────────────
SEMI_SUPERVISED_LABELED = 500_000             # Total labeled samples (250K per class)
SEMI_SUPERVISED_LABELED_PER_CLASS = 250_000   # Per class for labeled portion
SEMI_SUPERVISED_UNLABELED = 500_000           # Unlabeled samples (no EoF computed)
PSEUDO_LABEL_CONFIDENCE_THRESHOLD = 0.95      # Min softmax confidence to accept pseudo-label
SEMI_SUPERVISED_EPOCHS = 50                   # Training epochs for semi-supervised pipeline
GENERATION_CHUNK_SIZE = 10_000                # Chunk size for memory-efficient generation

# ──────────────────────────────────────────────────────────────────────────────
# CNN Architecture (XpookyNet — exact paper specification)
# ──────────────────────────────────────────────────────────────────────────────
# Two-qubit binary classifier
XPOOKY_CONV_FILTERS = [16, 32]       # Number of filters per conv layer
XPOOKY_KERNEL_SIZE = (3, 3)          # Kernel size for all conv layers
XPOOKY_POOL_SIZE = (2, 2)            # MaxPool size
XPOOKY_POOL_STRIDE = 2               # MaxPool stride
XPOOKY_LEAKY_ALPHA = 0.01            # LeakyReLU negative slope
XPOOKY_PADDING = "same"              # Conv padding

# ──────────────────────────────────────────────────────────────────────────────
# Training Hyperparameters (from paper Table 2)
# ──────────────────────────────────────────────────────────────────────────────
OPTIMIZER = "sgd"
LEARNING_RATE = 1e-3
MOMENTUM = 0.9
BATCH_SIZE = 256
EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10
LR_REDUCE_FACTOR = 0.1               # Reduce LR by 10× on plateau
LR_REDUCE_PATIENCE = 5               # Wait 5 epochs before reducing LR
MIN_LR = 1e-7

# Data splitting
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# ──────────────────────────────────────────────────────────────────────────────
# Noise & Decoherence Parameters
# ──────────────────────────────────────────────────────────────────────────────
PURITY_LEVELS = [1.0, 0.83, 0.56, 0.37]
NOISE_TYPES = ["depolarizing", "amplitude_damping", "phase_damping"]

# Depolarizing noise probabilities corresponding to purity levels
# Purity(ρ) = Tr(ρ²) for depolarizing: Tr(ρ²) ≈ (1-p)² + p²/d + 2p(1-p)/d
# where d=4 for two-qubit system
DEPOLARIZING_PROBS = [0.0, 0.10, 0.30, 0.50]

# ──────────────────────────────────────────────────────────────────────────────
# Incomplete Tomography
# ──────────────────────────────────────────────────────────────────────────────
# Full tomography for 2 qubits: 15 independent Pauli measurements
# We test with progressively fewer measurements
TOMOGRAPHY_MEASUREMENT_COUNTS = [15, 12, 9, 6, 3]

# Pauli basis operators for 2-qubit tomography
PAULI_LABELS = ["II", "IX", "IY", "IZ",
                "XI", "XX", "XY", "XZ",
                "YI", "YX", "YY", "YZ",
                "ZI", "ZX", "ZY", "ZZ"]

# ──────────────────────────────────────────────────────────────────────────────
# Visualization
# ──────────────────────────────────────────────────────────────────────────────
PLOT_DPI = 150
PLOT_STYLE = "seaborn-v0_8-whitegrid"
COLORMAP = "viridis"
FIG_SIZE_SMALL = (6, 4)
FIG_SIZE_MEDIUM = (10, 6)
FIG_SIZE_LARGE = (14, 8)

# ──────────────────────────────────────────────────────────────────────────────
# Random Seed for Reproducibility
# ──────────────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
