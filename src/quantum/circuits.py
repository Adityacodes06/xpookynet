import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, DensityMatrix

def build_bell_circuit(state_index: int) -> QuantumCircuit:
    """
    Builds a QuantumCircuit for one of the four Bell states.
    
    state_index = 0: |Phi+> = (|00> + |11>) / sqrt(2)
    state_index = 1: |Phi-> = (|00> - |11>) / sqrt(2)
    state_index = 2: |Psi+> = (|01> + |10>) / sqrt(2)
    state_index = 3: |Psi-> = (|01> - |10>) / sqrt(2)
    
    Args:
        state_index: Int [0, 1, 2, 3]
        
    Returns:
        QuantumCircuit: The Qiskit quantum circuit.
    """
    qc = QuantumCircuit(2)
    
    if state_index == 0:
        qc.h(0)
        qc.cx(0, 1)
    elif state_index == 1:
        qc.x(0)
        qc.h(0)
        qc.cx(0, 1)
    elif state_index == 2:
        qc.h(0)
        qc.cx(0, 1)
        qc.x(1)
    elif state_index == 3:
        qc.x(0)
        qc.h(0)
        qc.cx(0, 1)
        qc.x(1)
    else:
        raise ValueError("Bell state index must be 0, 1, 2, or 3.")
        
    return qc

def build_ghz_circuit(n_qubits: int) -> QuantumCircuit:
    """
    Builds a QuantumCircuit for the N-qubit GHZ state: (|00...0> + |11...1>) / sqrt(2).
    """
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)
    return qc

def build_w_circuit(n_qubits: int) -> QuantumCircuit:
    """
    Builds a QuantumCircuit for the N-qubit W state:
        (|100...0> + |010...0> + ... + |000...1>) / sqrt(N).
        
    Uses controlled rotation gates.
    """
    qc = QuantumCircuit(n_qubits)
    
    # We rotate the first qubit
    theta = 2 * np.arccos(1.0 / np.sqrt(n_qubits))
    qc.ry(theta, 0)
    
    for i in range(1, n_qubits):
        # Calculate theta for next qubit
        remaining_qubits = n_qubits - i
        if remaining_qubits > 1:
            theta_i = 2 * np.arccos(1.0 / np.sqrt(remaining_qubits))
        else:
            theta_i = np.pi # Last qubit needs to pick up all remaining probability
            
        # Apply controlled RY gate from qubit i-1 to i
        # Since Ry(theta) is Ry, we can use cry or control ry
        qc.cry(theta_i, i - 1, i)
        
    # Standard W state preparation needs CX gates to distribute the excitation
    # For qubit 0 to n-1: CX(i, i-1)
    for i in range(n_qubits - 1, 0, -1):
        qc.cx(i, i - 1)
        
    # Flip the first qubit state because we want the state with exactly one '1'
    qc.x(0)
    
    return qc

def build_graph_state_circuit(n_qubits: int, edges: list) -> QuantumCircuit:
    """
    Builds a graph state on N qubits.
    1. Apply Hadamard H to all qubits.
    2. Apply controlled-Z (CZ) gates on all edges.
    
    Args:
        n_qubits: Number of qubits.
        edges: List of tuples (i, j) representing edges in the graph.
        
    Returns:
        QuantumCircuit: The graph state circuit.
    """
    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))
    for u, v in edges:
        qc.cz(u, v)
    return qc

def simulate_circuit(circuit: QuantumCircuit) -> tuple[Statevector, np.ndarray]:
    """
    Simulates a circuit and returns the statevector and density matrix.
    
    Args:
        circuit: Qiskit QuantumCircuit.
        
    Returns:
        tuple: (qiskit Statevector, numpy density matrix)
    """
    statevec = Statevector.from_instruction(circuit)
    rho_qiskit = DensityMatrix(statevec)
    return statevec, rho_qiskit.data

def draw_circuit(circuit: QuantumCircuit, filename: str) -> None:
    """
    Draws and saves the quantum circuit diagram.
    """
    fig = circuit.draw(output='mpl')
    fig.savefig(filename, bbox_inches='tight', dpi=150)
    plt.close(fig)

def plot_bloch_sphere(statevector: Statevector, filename: str) -> None:
    """
    Plots the Bloch sphere for a statevector.
    Note: Bloch sphere plotting is only for single qubits.
    If statevector is multi-qubit, it plots Bloch sphere for all qubits individually.
    """
    from qiskit.visualization import plot_bloch_multivector
    fig = plot_bloch_multivector(statevector)
    fig.savefig(filename, bbox_inches='tight', dpi=150)
    plt.close(fig)
