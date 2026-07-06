import numpy as np
from scipy.linalg import sqrtm

def concurrence(rho: np.ndarray) -> float:
    """
    Computes Wootters' concurrence for a 2-qubit density matrix.
    
    Concurrence is defined for a mixed state of two qubits as:
        C(rho) = max(0, lambda_1 - lambda_2 - lambda_3 - lambda_4)
    where lambda_i are the eigenvalues, in decreasing order, of the Hermitian matrix:
        R = sqrt(sqrt(rho) * rho_tilde * sqrt(rho))
    and rho_tilde = (sigma_y ⊗ sigma_y) * rho* * (sigma_y ⊗ sigma_y) is the spin-flipped state.
    
    Args:
        rho: A 4x4 complex numpy array representing the density matrix.
        
    Returns:
        float: Concurrence in the range [0, 1].
    """
    if rho.shape != (4, 4):
        raise ValueError("Concurrence is only defined for 2-qubit states (4x4 density matrix).")
        
    # Pauli-Y matrix
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma_y_y = np.kron(sigma_y, sigma_y)
    
    # Spin-flipped state: rho_tilde = (sigma_y ⊗ sigma_y) * rho* * (sigma_y ⊗ sigma_y)
    rho_conjugate = np.conj(rho)
    rho_tilde = sigma_y_y @ rho_conjugate @ sigma_y_y
    
    # R = sqrt(sqrt(rho) * rho_tilde * sqrt(rho))
    try:
        sqrt_rho = sqrtm(rho)
        # Ensure it's clean and doesn't contain numerical noise
        sqrt_rho = 0.5 * (sqrt_rho + sqrt_rho.conj().T)
        
        R2 = sqrt_rho @ rho_tilde @ sqrt_rho
        # Find eigenvalues of R^2 to get sqrt of eigenvalues of R
        evals2 = np.linalg.eigvalsh(R2)
        # Sort eigenvalues in descending order and clip negative values due to numerical instability
        evals = np.sqrt(np.maximum(0.0, evals2))
        evals = np.sort(evals)[::-1]
        
        c = evals[0] - evals[1] - evals[2] - evals[3]
        return float(max(0.0, c))
    except Exception as e:
        # Fallback for numerical instability
        # We can also compute eigenvalues of rho * rho_tilde directly:
        # lambda_i are the square roots of eigenvalues of rho * rho_tilde
        try:
            R_direct = rho @ rho_tilde
            evals_direct = np.linalg.eigvals(R_direct)
            evals = np.sqrt(np.maximum(0.0, np.real(evals_direct)))
            evals = np.sort(evals)[::-1]
            c = evals[0] - evals[1] - evals[2] - evals[3]
            return float(max(0.0, c))
        except Exception:
            return 0.0

def entanglement_of_formation(rho: np.ndarray) -> float:
    """
    Computes the Entanglement of Formation (EoF) for a 2-qubit density matrix.
    
    EoF is related to concurrence C by:
        E_f(C) = h((1 + sqrt(1 - C^2)) / 2)
    where h(x) = -x*log2(x) - (1-x)*log2(1-x) is the binary entropy function.
    
    Args:
        rho: A 4x4 complex numpy array representing the density matrix.
        
    Returns:
        float: Entanglement of formation in the range [0, 1].
    """
    c = concurrence(rho)
    if c <= 0.0:
        return 0.0
    if c >= 1.0:
        return 1.0
        
    val = (1.0 + np.sqrt(1.0 - c**2)) / 2.0
    
    # Binary entropy function
    h = -val * np.log2(val) - (1.0 - val) * np.log2(1.0 - val)
    return float(h)

def partial_transpose(rho: np.ndarray, dims: list, subsystem: int) -> np.ndarray:
    """
    Computes the partial transpose of a density matrix with respect to a subsystem.
    
    Args:
        rho: np.ndarray of shape (d, d) representing the density matrix.
        dims: list of subsystem dimensions (e.g., [2, 2] for 2 qubits).
        subsystem: Index of subsystem to transpose (0-indexed).
        
    Returns:
        np.ndarray: The partial transposed matrix.
    """
    n_subsystems = len(dims)
    # Reshape density matrix to a tensor with 2 * n_subsystems indices:
    # (row_sub1, row_sub2, ..., col_sub1, col_sub2, ...)
    reshape_dims = dims + dims
    tensor = rho.reshape(reshape_dims)
    
    # Transpose indices for the specified subsystem
    # The row index for subsystem is `subsystem`
    # The col index for subsystem is `n_subsystems + subsystem`
    perm = list(range(2 * n_subsystems))
    perm[subsystem], perm[n_subsystems + subsystem] = perm[n_subsystems + subsystem], perm[subsystem]
    
    transposed_tensor = np.transpose(tensor, perm)
    
    # Reshape back to 2D matrix
    total_dim = np.prod(dims)
    return transposed_tensor.reshape((total_dim, total_dim))

def is_entangled_ppt(rho: np.ndarray, dims: list = [2, 2], subsystem: int = 1) -> bool:
    """
    Checks if a state is entangled using the Peres-Horodecki (PPT) criterion.
    For 2x2 and 2x3 systems, PPT is a necessary and sufficient condition for separability.
    If the partial transpose has at least one negative eigenvalue, the state is entangled.
    
    Args:
        rho: np.ndarray representing the density matrix.
        dims: Subsystem dimensions. Default is [2, 2] (two qubits).
        subsystem: The subsystem to transpose. Default is 1.
        
    Returns:
        bool: True if entangled, False if separable.
    """
    rho_pt = partial_transpose(rho, dims, subsystem)
    # Get eigenvalues of the partial transpose
    evals = np.linalg.eigvalsh(rho_pt)
    # Check if any eigenvalue is negative (modulo numerical tolerance)
    return any(val < -1e-9 for val in evals)

def partial_trace(rho: np.ndarray, dims: list, trace_out: int) -> np.ndarray:
    """
    Computes the partial trace of a density matrix by tracing out a specified subsystem.
    
    Args:
        rho: np.ndarray representing the density matrix.
        dims: list of subsystem dimensions (e.g., [2, 2, 2] for 3 qubits).
        trace_out: Index of subsystem to trace out (0-indexed).
        
    Returns:
        np.ndarray: The reduced density matrix.
    """
    n_subsystems = len(dims)
    reshape_dims = dims + dims
    tensor = rho.reshape(reshape_dims)
    
    # We want to trace out subsystem `trace_out`
    # Row index: trace_out
    # Column index: n_subsystems + trace_out
    # In np.tensordot or np.einsum, we sum over these two indices.
    # Let's construct an einsum subscript
    # e.g., for 3 qubits, if trace_out = 1:
    # input indices: a, b, c, d, e, f
    # we trace out b and e (which means b == e)
    # output indices: a, c, d, f
    chars = 'abcdefghijklmnopqrstuvwxyz'
    in_indices = list(chars[:2*n_subsystems])
    
    # Make column index equal to row index for the traced-out subsystem
    in_indices[n_subsystems + trace_out] = in_indices[trace_out]
    
    # Output indices exclude the traced-out subsystem row and column
    out_row_indices = [in_indices[i] for i in range(n_subsystems) if i != trace_out]
    out_col_indices = [in_indices[n_subsystems + i] for i in range(n_subsystems) if i != trace_out]
    out_indices = out_row_indices + out_col_indices
    
    einsum_str = "".join(in_indices) + "->" + "".join(out_indices)
    reduced_tensor = np.einsum(einsum_str, tensor)
    
    # Reshape back to a square matrix
    remaining_dims = [dims[i] for i in range(n_subsystems) if i != trace_out]
    total_dim = np.prod(remaining_dims)
    return reduced_tensor.reshape((total_dim, total_dim))

def purity(rho: np.ndarray) -> float:
    """
    Computes the purity of a quantum state: Tr(rho^2).
    
    Args:
        rho: np.ndarray representing the density matrix.
        
    Returns:
        float: Purity in the range [1/d, 1].
    """
    return float(np.real(np.trace(rho @ rho)))

def negativity(rho: np.ndarray, dims: list, subsystem: int) -> float:
    """
    Computes the negativity of a density matrix across a given bipartition.
    
    Negativity is defined as:
        N(rho) = sum_i max(0, -lambda_i)
    where lambda_i are the eigenvalues of the partial transpose of rho
    with respect to the specified subsystem.
    
    Args:
        rho: np.ndarray representing the density matrix.
        dims: list of subsystem dimensions (e.g., [2, 2, 2] for 3 qubits).
        subsystem: Index of the subsystem to transpose (0-indexed).
        
    Returns:
        float: Negativity value.
    """
    rho_pt = partial_transpose(rho, dims, subsystem)
    # Get eigenvalues of the partial transpose
    evals = np.linalg.eigvalsh(rho_pt)
    # Negativity is the sum of the absolute values of the negative eigenvalues
    neg_evals = evals[evals < -1e-9]
    return float(np.sum(np.abs(neg_evals)))

def degree_of_entanglement_3qubit(rho: np.ndarray) -> float:
    """
    Computes the degree of entanglement for a 3-qubit density matrix.
    
    For a 3-qubit state, the degree of entanglement is defined as:
        E(rho) = 2 * max( N(rho_{A|BC}), N(rho_{B|AC}), N(rho_{C|AB}) )
    where N is the negativity of the bipartition. The factor of 2 scales the
    measure so that it lies in the range [0, 1], with 1.0 representing
    maximally entangled states (like Bell, GHZ, and W states).
    
    Args:
        rho: A 8x8 complex numpy array representing the 3-qubit density matrix.
        
    Returns:
        float: Degree of entanglement in the range [0, 1].
    """
    if rho.shape != (8, 8):
        raise ValueError("degree_of_entanglement_3qubit is only defined for 3-qubit states (8x8 density matrix).")
        
    # Bipartition A|BC: dims = [2, 4], transpose subsystem 0 (A)
    neg_a = negativity(rho, dims=[2, 4], subsystem=0)
    
    # Bipartition B|AC: dims = [2, 2, 2], transpose subsystem 1 (B)
    neg_b = negativity(rho, dims=[2, 2, 2], subsystem=1)
    
    # Bipartition C|AB: dims = [4, 2], transpose subsystem 1 (C)
    neg_c = negativity(rho, dims=[4, 2], subsystem=1)
    
    # Return 2 * max negativity, clipped to [0, 1]
    deg = 2.0 * max(neg_a, neg_b, neg_c)
    return float(np.clip(deg, 0.0, 1.0))

