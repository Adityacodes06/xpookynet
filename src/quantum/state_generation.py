import numpy as np
from tqdm import tqdm
from src.quantum.entanglement import entanglement_of_formation, is_entangled_ppt, partial_trace, partial_transpose

def generate_random_density_matrix(dim: int, rank: int = None, seed: int = None) -> np.ndarray:
    """
    Generates a random density matrix from the Ginibre ensemble.
    Guarantees Hermiticity, positive semi-definiteness, and unit trace:
        rho = G * G_dagger / Tr(G * G_dagger)
        
    Args:
        dim: Dimension of the Hilbert space.
        rank: Rank of the density matrix (if None, full rank is generated).
        seed: Random seed.
        
    Returns:
        np.ndarray: A dim x dim complex density matrix.
    """
    if seed is not None:
        np.random.seed(seed)
        
    if rank is None:
        rank = dim
        
    # Ginibre ensemble matrix
    G = (np.random.normal(size=(dim, rank)) + 1j * np.random.normal(size=(dim, rank))) / np.sqrt(2.0)
    
    # Construct rho
    rho = G @ G.conj().T
    rho /= np.trace(rho)
    
    return rho

def generate_separable_state(dim_a: int = 2, dim_b: int = 2, seed: int = None) -> np.ndarray:
    """
    Generates a random separable two-subsystem density matrix: rho = rho_A ⊗ rho_B
    
    Args:
        dim_a: Dimension of subsystem A.
        dim_b: Dimension of subsystem B.
        seed: Random seed.
        
    Returns:
        np.ndarray: A (dim_a*dim_b) x (dim_a*dim_b) complex density matrix.
    """
    if seed is not None:
        np.random.seed(seed)
        
    rho_a = generate_random_density_matrix(dim_a)
    rho_b = generate_random_density_matrix(dim_b)
    
    return np.kron(rho_a, rho_b)

def generate_bell_state(which: int) -> np.ndarray:
    """
    Generates one of the four Bell states as a density matrix.
    
    which = 0: |Phi+> = (|00> + |11>) / sqrt(2)
    which = 1: |Phi-> = (|00> - |11>) / sqrt(2)
    which = 2: |Psi+> = (|01> + |10>) / sqrt(2)
    which = 3: |Psi-> = (|01> - |10>) / sqrt(2)
    
    Args:
        which: Integer index [0, 1, 2, 3].
        
    Returns:
        np.ndarray: 4x4 density matrix.
    """
    zero = np.array([1, 0])
    one = np.array([0, 1])
    
    ket00 = np.kron(zero, zero)
    ket11 = np.kron(one, one)
    ket01 = np.kron(zero, one)
    ket10 = np.kron(one, zero)
    
    if which == 0:
        psi = (ket00 + ket11) / np.sqrt(2)
    elif which == 1:
        psi = (ket00 - ket11) / np.sqrt(2)
    elif which == 2:
        psi = (ket01 + ket10) / np.sqrt(2)
    elif which == 3:
        psi = (ket01 - ket10) / np.sqrt(2)
    else:
        raise ValueError("Bell state index must be 0, 1, 2, or 3.")
        
    return np.outer(psi, psi.conj())

def generate_ghz_state(n_qubits: int) -> np.ndarray:
    """
    Generates an N-qubit GHZ state: (|00...0> + |11...1>) / sqrt(2)
    as a density matrix.
    """
    dim = 2**n_qubits
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2.0)
    psi[dim - 1] = 1.0 / np.sqrt(2.0)
    return np.outer(psi, psi.conj())

def generate_w_state(n_qubits: int) -> np.ndarray:
    """
    Generates an N-qubit W state: (|100...0> + |010...0> + ... + |000...1>) / sqrt(2)
    as a density matrix.
    """
    dim = 2**n_qubits
    psi = np.zeros(dim, dtype=complex)
    for i in range(n_qubits):
        psi[2**i] = 1.0 / np.sqrt(n_qubits)
    return np.outer(psi, psi.conj())

def generate_two_qubit_dataset(n_entangled: int, n_separable: int, seed: int = 42) -> dict:
    """
    Generates a dataset of random two-qubit density matrices.
    
    Args:
        n_entangled: Number of entangled density matrices (label = 1, EoF > 0).
        n_separable: Number of separable density matrices (label = 0, EoF = 0).
        seed: Random seed.
        
    Returns:
        dict: containing 'density_matrices', 'labels', 'eof_values'.
    """
    np.random.seed(seed)
    density_matrices = []
    labels = []
    eof_values = []
    
    # Generate entangled states
    print(f"Generating {n_entangled} entangled states...")
    count = 0
    pbar = tqdm(total=n_entangled)
    while count < n_entangled:
        # Generate random state
        rho = generate_random_density_matrix(4)
        eof = entanglement_of_formation(rho)
        if eof > 1e-4:
            density_matrices.append(rho)
            labels.append(1)
            eof_values.append(eof)
            count += 1
            pbar.update(1)
    pbar.close()
            
    # Generate separable states
    print(f"Generating {n_separable} separable states...")
    count = 0
    pbar = tqdm(total=n_separable)
    while count < n_separable:
        # Separable states can be generated as product states, or statistical mixtures of product states
        # To make it realistic, we mix random product states (convex combination)
        # rho = sum_i p_i |psi_A^i ⊗ psi_B^i><psi_A^i ⊗ psi_B^i|
        # Let's generate a convex combination of 2 to 5 random product states
        num_terms = np.random.randint(2, 6)
        probs = np.random.dirichlet(np.ones(num_terms))
        rho = np.zeros((4, 4), dtype=complex)
        for p in probs:
            rho += p * generate_separable_state(2, 2)
            
        # Verify it is separable via PPT criterion
        if not is_entangled_ppt(rho):
            density_matrices.append(rho)
            labels.append(0)
            eof_values.append(0.0)
            count += 1
            pbar.update(1)
    pbar.close()
            
    # Convert lists to numpy arrays
    return {
        'density_matrices': np.array(density_matrices, dtype=complex),
        'labels': np.array(labels, dtype=int),
        'eof_values': np.array(eof_values, dtype=float)
    }

def generate_three_qubit_dataset(n_per_class: int, seed: int = 42) -> dict:
    """
    Generates a dataset of three-qubit density matrices across 5 classes:
    Class 0: Fully Separable (A-B-C)
    Class 1: Partial Separable - biseparable AB-C
    Class 2: Partial Separable - biseparable A-BC
    Class 3: Partial Separable - biseparable AC-B
    Class 4: Fully Entangled (GHZ, W, and genuinely entangled states)
    
    Args:
        n_per_class: Number of density matrices to generate per class.
        seed: Random seed.
        
    Returns:
        dict: containing 'density_matrices', 'labels', 'class_names'.
    """
    np.random.seed(seed)
    density_matrices = []
    labels = []
    class_names = [
        'fully_separable', 
        'AB_C', 
        'A_BC', 
        'AC_B', 
        'fully_entangled'
    ]
    
    # Class 0: Fully Separable A-B-C
    print("Generating Class 0: Fully Separable states...")
    for _ in tqdm(range(n_per_class)):
        # Mix 2-4 product states of 3 single qubits
        num_terms = np.random.randint(2, 5)
        probs = np.random.dirichlet(np.ones(num_terms))
        rho = np.zeros((8, 8), dtype=complex)
        for p in probs:
            rho_a = generate_random_density_matrix(2)
            rho_b = generate_random_density_matrix(2)
            rho_c = generate_random_density_matrix(2)
            rho += p * np.kron(np.kron(rho_a, rho_b), rho_c)
        density_matrices.append(rho)
        labels.append(0)
        
    # Helper to generate biseparable states
    def generate_biseparable(entangled_idx1, entangled_idx2, sep_idx):
        # Generate an entangled 2-qubit state rho_12, and a separable 1-qubit state rho_3
        # Then place them in the correct tensor product order
        rho_12 = generate_random_density_matrix(4)
        while not is_entangled_ppt(rho_12):
            rho_12 = generate_random_density_matrix(4)
        rho_3 = generate_random_density_matrix(2)
        
        # We need to construct the 3-qubit density matrix. Let's do it by reshapes
        # Or tensor product and transposing indices.
        # Simple method:
        # Standard order: AB ⊗ C (if entangled_idx1=0, entangled_idx2=1, sep_idx=2)
        if entangled_idx1 == 0 and entangled_idx2 == 1: # AB_C
            return np.kron(rho_12, rho_3)
        elif entangled_idx1 == 1 and entangled_idx2 == 2: # A_BC
            return np.kron(rho_3, rho_12)
        elif entangled_idx1 == 0 and entangled_idx2 == 2: # AC_B
            # We want AC ⊗ B. Let's do AB ⊗ C first (representing A ⊗ C ⊗ B),
            # then transpose indices to swap the 2nd and 3rd qubits.
            rho_ac_b = np.kron(rho_12, rho_3)
            # rho_ac_b has shape (8, 8). Let's reshape to (2,2,2, 2,2,2)
            tensor = rho_ac_b.reshape((2, 2, 2, 2, 2, 2))
            # Swap qubits B and C (indices 1 and 2, and 4 and 5)
            # original row: A(0), B(1), C(2) -> we want A(0), C(2), B(1)
            # original col: A(3), B(4), C(5) -> we want A(3), C(5), B(4)
            tensor_perm = np.transpose(tensor, (0, 2, 1, 3, 5, 4))
            return tensor_perm.reshape((8, 8))
            
    # Class 1: AB_C
    print("Generating Class 1: biseparable AB-C states...")
    for _ in tqdm(range(n_per_class)):
        rho = generate_biseparable(0, 1, 2)
        density_matrices.append(rho)
        labels.append(1)
        
    # Class 2: A_BC
    print("Generating Class 2: biseparable A-BC states...")
    for _ in tqdm(range(n_per_class)):
        rho = generate_biseparable(1, 2, 0)
        density_matrices.append(rho)
        labels.append(2)
        
    # Class 3: AC_B
    print("Generating Class 3: biseparable AC-B states...")
    for _ in tqdm(range(n_per_class)):
        rho = generate_biseparable(0, 2, 1)
        density_matrices.append(rho)
        labels.append(3)
        
    # Class 4: Fully Entangled
    print("Generating Class 4: Fully Entangled states...")
    # Mix GHZ, W, and random genuine tripartite entangled states
    for i in tqdm(range(n_per_class)):
        choice = i % 3
        if choice == 0:
            # Random perturb GHZ state
            ghz = generate_ghz_state(3)
            perturb = generate_random_density_matrix(8)
            rho = 0.8 * ghz + 0.2 * perturb
        elif choice == 1:
            # Random perturb W state
            w = generate_w_state(3)
            perturb = generate_random_density_matrix(8)
            rho = 0.8 * w + 0.2 * perturb
        else:
            # Random state that is genuinely entangled (PPT negative for all bipartitions)
            while True:
                rho = generate_random_density_matrix(8)
                # PPT across AB-C
                # PPT across A-BC
                # PPT across AC-B
                # For 3 qubits, dims = [2, 2, 2].
                # We can check is_entangled_ppt for different bipartitions.
                # If it's entangled across all three bipartitions, it's genuinely/fully entangled.
                ent_ab_c = is_entangled_ppt(rho, dims=[4, 2], subsystem=0)
                ent_a_bc = is_entangled_ppt(rho, dims=[2, 4], subsystem=0)
                # For AC_B, we check after swapping B and C (or dims=[2, 2, 2] with subsystem indices)
                # Let's just check if it violates PPT on all bipartitions.
                # A vs BC: dims=[2, 4], transpose subsystem 0 (A)
                # B vs AC: dims=[2, 2, 2], transpose subsystem 1 (B)
                # C vs AB: dims=[4, 2], transpose subsystem 1 (C)
                pt_a = partial_transpose(rho, dims=[2, 4], subsystem=0)
                pt_b = partial_transpose(rho, dims=[2, 2, 2], subsystem=1)
                pt_c = partial_transpose(rho, dims=[4, 2], subsystem=1)
                
                evals_a = np.linalg.eigvalsh(pt_a)
                evals_b = np.linalg.eigvalsh(pt_b)
                evals_c = np.linalg.eigvalsh(pt_c)
                
                if any(v < -1e-5 for v in evals_a) and any(v < -1e-5 for v in evals_b) and any(v < -1e-5 for v in evals_c):
                    break
        density_matrices.append(rho)
        labels.append(4)
        
    return {
        'density_matrices': np.array(density_matrices, dtype=complex),
        'labels': np.array(labels, dtype=int),
        'class_names': class_names
    }
