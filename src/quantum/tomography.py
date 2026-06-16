import numpy as np
from src.data.tensor_conversion import density_matrix_to_tensor

def pauli_matrices() -> dict:
    """
    Returns the standard 2x2 Pauli matrices: I, X, Y, Z.
    """
    I = np.eye(2, dtype=complex)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    return {'I': I, 'X': X, 'Y': Y, 'Z': Z}

def two_qubit_pauli_basis() -> list:
    """
    Generates all 16 two-qubit Pauli operators: sigma_i ⊗ sigma_j.
    Returns a list of tuples (name, matrix).
    """
    paulis = pauli_matrices()
    basis = []
    for name1, op1 in paulis.items():
        for name2, op2 in paulis.items():
            name = name1 + name2
            matrix = np.kron(op1, op2)
            basis.append((name, matrix))
    return basis

def compute_pauli_expectations(rho: np.ndarray) -> np.ndarray:
    """
    Computes expectation values of all 16 two-qubit Pauli operators:
        e_ij = Tr(rho * (sigma_i ⊗ sigma_j))
        
    Args:
        rho: np.ndarray complex 4x4 density matrix.
        
    Returns:
        np.ndarray: array of 16 float expectation values.
    """
    basis = two_qubit_pauli_basis()
    expectations = []
    for name, op in basis:
        val = np.real(np.trace(rho @ op))
        expectations.append(val)
    return np.array(expectations)

def reconstruct_from_expectations(expectations: np.ndarray) -> np.ndarray:
    """
    Reconstructs the 2-qubit density matrix from its 16 Pauli expectations:
        rho = 1/4 * sum_{i,j} e_ij * (sigma_i ⊗ sigma_j)
        
    Args:
        expectations: 16-element array of expectation values in standard order.
        
    Returns:
        np.ndarray: 4x4 complex density matrix.
    """
    basis = two_qubit_pauli_basis()
    rho = np.zeros((4, 4), dtype=complex)
    for idx, (name, op) in enumerate(basis):
        rho += expectations[idx] * op
    return rho / 4.0

def simulate_incomplete_tomography(rho: np.ndarray, n_measurements: int, seed: int = None) -> np.ndarray:
    """
    Simulates incomplete quantum state tomography on a 2-qubit state.
    We measure only a subset of the 15 non-trivial Pauli operators (II is always measured/known to be 1.0).
    Expectation values for unmeasured operators are set to 0.0.
    
    Args:
        rho: np.ndarray 4x4 density matrix.
        n_measurements: Integer [0, 15] representing number of Pauli operators measured.
        seed: Random seed.
        
    Returns:
        np.ndarray: Reconstructed 4x4 complex density matrix (which may be unphysical).
    """
    if seed is not None:
        np.random.seed(seed)
        
    expectations = compute_pauli_expectations(rho)
    
    # expectations[0] is 'II' which is always 1.0 (normalization)
    # The other 15 operators are index 1 to 15
    indices_to_measure = np.arange(1, 16)
    
    # Select which non-trivial indices to keep
    measured_indices = np.random.choice(indices_to_measure, size=n_measurements, replace=False)
    
    # Reconstructed expectations
    reconstructed_expectations = np.zeros(16)
    reconstructed_expectations[0] = 1.0 # 'II' expectation is always 1.0
    
    for idx in measured_indices:
        reconstructed_expectations[idx] = expectations[idx]
        
    return reconstruct_from_expectations(reconstructed_expectations)

def evaluate_incomplete_tomography(rhos: np.ndarray, labels: np.ndarray, model, measurement_counts: list, seed: int = 42) -> dict:
    """
    Evaluates the accuracy of a trained model on states reconstructed via incomplete tomography.
    
    Args:
        rhos: np.ndarray of shape (N, 4, 4) complex density matrices.
        labels: np.ndarray of shape (N,) binary labels.
        model: Trained Keras/TF classification model.
        measurement_counts: List of integers [0, 15] for measurements.
        seed: Random seed.
        
    Returns:
        dict: mapping measurement count -> accuracy.
    """
    np.random.seed(seed)
    results = {}
    
    for count in measurement_counts:
        degraded_rhos = []
        for rho in rhos:
            degraded_rho = simulate_incomplete_tomography(rho, count)
            degraded_rhos.append(degraded_rho)
            
        degraded_rhos = np.array(degraded_rhos)
        # Convert to tensors
        tensors = np.array([density_matrix_to_tensor(r) for r in degraded_rhos])
        
        # Predict
        preds = model.predict(tensors, batch_size=256, verbose=0)
        pred_labels = np.argmax(preds, axis=1)
        
        acc = np.mean(pred_labels == labels)
        results[count] = float(acc)
        print(f"Measurements: {count}/15 -> Accuracy: {acc:.4f}")
        
    return results
