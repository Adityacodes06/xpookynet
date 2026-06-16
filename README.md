# XpookyNet: Quantum Entanglement Detection via Convolutional Neural Networks

This repository contains a complete, mathematically rigorous, and production-grade reproduction of the research pipeline described in the paper:

> **XpookyNet: Advancement in Quantum System Analysis through Convolutional Neural Networks for Detection of Entanglement**
> *Ali Kookani, Yashar Mafi, Pouria Kazemikhah, Hadi Aghababa, Kianoush Fouladi, & Mojtaba Barati*
> Published in **Quantum Machine Intelligence**, Volume 6, Article 50 (2024).
> DOI: [10.1007/s42484-024-00183-y](https://doi.org/10.1007/s42484-024-00183-y) | arXiv: [2309.03890](https://arxiv.org/abs/2309.03890)

---

## Key Features

1. **Quantum State Generation**: ginibre ensemble random state generation, Bell states, GHZ states, W states, and product states.
2. **Entanglement Measures**: pure NumPy implementation of Wootters' concurrence, Entanglement of Formation (EoF), Peres-Horodecki (PPT) criterion, and partial trace.
3. **Tensor Conversion**: mapping complex $d \times d$ density matrices to $(d, d, 2)$ real-valued tensors representing real and imaginary components.
4. **CNN Models**:
   - Exact **XpookyNet** 2-layer classifier and regressor from the paper.
   - **XpookyNet Extended** including separable convolutions, batch normalization, residual links, and dropout for comparison.
5. **Noisy State Simulation**: depolarization, amplitude damping, and phase damping noise channels implemented via Kraus operators.
6. **Incomplete Tomography**: partial state reconstruction from limited Pauli measurement expectation values ($15$ down to $3$).
7. **Evaluation**: MCC, FNR, MAE, R², and accuracy tracking across noise and incompleteness levels.
8. **Interactive IDE Workspace**: A built-in web-based workspace at `ide/index.html` to explore the codebase and run real-time, interactive quantum simulations.

---

## Installation & Setup

1. Clone the repository and navigate to the project directory:
   ```bash
   cd /Users/vartikasrivastava/Documents/xpookynet
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   Or install the package in editable mode:
   ```bash
   pip install -e .
   ```

---

## Code Explorer & Simulation IDE

You can explore the files and run simulations interactively via the **Antigravity IDE**!
To open it, open the following file in your browser:
```
file:///Users/vartikasrivastava/Documents/xpookynet/ide/index.html
```

---

## CLI Usage

### 1. Execute End-to-End Pipeline
Runs dataset generation, model training, evaluation under noise/incomplete tomography, and saves all plots in one go:
```bash
python scripts/run_all.py --quick
```
*(Remove `--quick` to run with the full paper datasets, warning: takes ~30-60 minutes depending on hardware).*

### 2. Generate Datasets
- **Two-Qubit State Generation**:
  ```bash
  python scripts/generate_two_qubit_data.py --samples 5000 --quick
  ```
- **Three-Qubit State Generation**:
  ```bash
  python scripts/generate_three_qubit_data.py --samples 2000 --quick
  ```

### 3. Train Models
- **Two-Qubit Classifier & Regressor**:
  ```bash
  python scripts/train_two_qubit.py --epochs 50 --batch_size 256
  ```
- **Three-Qubit Multi-Class Classifier**:
  ```bash
  python scripts/train_three_qubit.py --epochs 50 --batch_size 256
  ```

### 4. Evaluate Robustness
- **Evaluate under Noise**:
  ```bash
  python scripts/evaluate_noise.py --model_name xpookynet
  ```
- **Evaluate under Incomplete Tomography**:
  ```bash
  python scripts/evaluate_tomography.py --model_name xpookynet
  ```

---

## Core Directory Structure

- `src/quantum/`: Wootters' concurrence, EoF, PPT criterion, Kraus noise operators, tomography.
- `src/data/`: Conversion from density matrix to real-valued channels, dataset builders.
- `src/models/`: CNN models (XpookyNet & XpookyNet Extended), callbacks.
- `src/training/`: Scripts to handle SGD learning loops.
- `src/evaluation/`: Metric trackers for MCC, FNR, MAE, R².
- `src/visualization/`: Visualizers for heatmaps, loss curves, and performance degradation.
- `scripts/`: Command-line tools to execute pipelines.
- `ide/`: Static web interface containing file explorer and interactive JS quantum simulator.
