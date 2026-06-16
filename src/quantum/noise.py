import numpy as np

def depolarizing_channel(rho: np.ndarray, p: float) -> np.ndarray:
    """
    Applies the depolarizing channel to a density matrix.
    
    epsilon(rho) = (1 - p) * rho + p * (I / d)
    where d is the dimension of the density matrix.
    
    Args:
        rho: np.ndarray representing the density matrix.
        p: Depolarizing probability parameter in [0, 1].
        
    Returns:
        np.ndarray: Noisy density matrix.
    """
    d = rho.shape[0]
    identity = np.eye(d, dtype=complex)
    return (1.0 - p) * rho + p * (identity / d)

def amplitude_damping_channel(rho: np.ndarray, gamma: float) -> np.ndarray:
    """
    Applies the amplitude damping (energy relaxation) channel to all qubits.
    
    Single-qubit Kraus operators:
        E0 = [[1, 0], [0, sqrt(1 - gamma)]]
        E1 = [[0, sqrt(gamma)], [0, 0]]
        
    For an N-qubit system, we apply this channel to each qubit individually.
    Equivalently, the N-qubit Kraus operators are tensor products of single-qubit operators.
    
    Args:
        rho: np.ndarray representing the density matrix of size (2^N, 2^N).
        gamma: Damping probability parameter in [0, 1].
        
    Returns:
        np.ndarray: Noisy density matrix.
    """
    dim = rho.shape[0]
    n_qubits = int(np.log2(dim))
    
    # Single-qubit Kraus operators
    E0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)
    E1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    single_ops = [E0, E1]
    
    # Generate multi-qubit Kraus operators via tensor products
    # There are 2^N operators
    kraus_ops = []
    # We can use binary representation to construct all tensor products
    for i in range(2**n_qubits):
        bin_str = format(i, f'0{n_qubits}b')
        op = single_ops[int(bin_str[0])]
        for bit in bin_str[1:]:
            op = np.kron(op, single_ops[int(bit)])
        kraus_ops.append(op)
        
    # Apply Kraus operators: epsilon(rho) = sum_k E_k * rho * E_k_dagger
    rho_noisy = np.zeros_like(rho, dtype=complex)
    for E in kraus_ops:
        rho_noisy += E @ rho @ E.conj().T
        
    return rho_noisy

def phase_damping_channel(rho: np.ndarray, lam: float) -> np.ndarray:
    """
    Applies the phase damping (dephasing) channel to all qubits.
    
    Single-qubit Kraus operators:
        E0 = [[1, 0], [0, sqrt(1 - lam)]]
        E1 = [[0, 0], [0, sqrt(lam)]]
        
    For N-qubits, we apply this to each qubit (tensor products of single-qubit Kraus operators).
    
    Args:
        rho: np.ndarray representing the density matrix.
        lam: Dephasing parameter in [0, 1].
        
    Returns:
        np.ndarray: Noisy density matrix.
    """
    dim = rho.shape[0]
    n_qubits = int(np.log2(dim))
    
    # Single-qubit Kraus operators
    E0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - lam)]], dtype=complex)
    E1 = np.array([[0.0, 0.0], [0.0, np.sqrt(lam)]], dtype=complex)
    single_ops = [E0, E1]
    
    # Generate multi-qubit Kraus operators via tensor products
    kraus_ops = []
    for i in range(2**n_qubits):
        bin_str = format(i, f'0{n_qubits}b')
        op = single_ops[int(bin_str[0])]
        for bit in bin_str[1:]:
            op = np.kron(op, single_ops[int(bit)])
        kraus_ops.append(op)
        
    # Apply Kraus operators
    rho_noisy = np.zeros_like(rho, dtype=complex)
    for E in kraus_ops:
        rho_noisy += E @ rho @ E.conj().T
        
    return rho_noisy

def apply_noise(rho: np.ndarray, noise_type: str, param: float) -> np.ndarray:
    """
    Dispatcher to apply specified noise to the density matrix.
    
    Args:
        rho: np.ndarray density matrix.
        noise_type: 'depolarizing', 'amplitude_damping', or 'phase_damping'.
        param: Noise parameter.
        
    Returns:
        np.ndarray: Noisy density matrix.
    """
    if noise_type == 'depolarizing':
        return depolarizing_channel(rho, param)
    elif noise_type == 'amplitude_damping':
        return amplitude_damping_channel(rho, param)
    elif noise_type == 'phase_damping':
        return phase_damping_channel(rho, param)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

def purity_after_depolarizing(p: float, d: int) -> float:
    """
    Returns the theoretical purity of a maximally mixed state after depolarizing:
        Tr(rho_noisy^2) for pure initial state rho.
        Tr(rho_noisy^2) = (1 - p)^2 + (p^2 / d) + 2*p*(1-p)/d
    """
    # For a pure state (Tr(rho^2) = 1):
    # rho_noisy = (1-p) rho + p I/d
    # rho_noisy^2 = (1-p)^2 rho^2 + 2*p*(1-p) rho/d + p^2 I/d^2
    # Tr(rho_noisy^2) = (1-p)^2 + 2*p*(1-p)/d + p^2 / d
    return (1.0 - p)**2 + 2.0 * p * (1.0 - p) / d + (p**2) / d

def depolarizing_param_for_purity(target_purity: float, d: int) -> float:
    """
    Solves for the depolarizing parameter p that yields a target purity for a pure initial state.
    We solve the quadratic equation:
        (1 - 1/d) * p^2 - 2 * (1 - 1/d) * p + (1 - target_purity) = 0
    Let A = (1 - 1/d). Then:
        A * p^2 - 2 * A * p + (1 - target_purity) = 0
    Applying quadratic formula:
        p = [2*A - sqrt(4*A^2 - 4*A*(1-target_purity))] / (2*A)
          = 1 - sqrt(1 - (1 - target_purity)/A)
          = 1 - sqrt( (target_purity - 1/d) / (1 - 1/d) )
    """
    A = 1.0 - 1.0 / d
    val = (target_purity - 1.0/d) / A
    if val < 0.0:
        return 1.0 # Maximum mixing
    return 1.0 - np.sqrt(val)
