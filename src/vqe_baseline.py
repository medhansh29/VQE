import pennylane as qml
from pennylane import numpy as np

# 1. Define the Molecule
symbols = ["H", "H"]
# Place atoms on the z-axis separated by 0.734 Å
coordinates = np.array([0.0, 0.0, -0.367, 0.0, 0.0, 0.367])

print("Generating the molecular Hamiltonian...")
# Generate the qubit Hamiltonian using Jordan-Wigner mapping
H, qubits = qml.qchem.molecular_hamiltonian(symbols, coordinates)
print(f"Number of qubits required: {qubits}")

# 2. Build the Ansatz
dev = qml.device("default.qubit", wires=qubits)

def hardware_efficient_ansatz(params, wires):
    """
    Custom Hardware Efficient Ansatz using RY and CNOT gates.
    `params` should have shape (layers, num_wires).
    """
    layers = params.shape[0]
    num_wires = len(wires)
    
    for layer in range(layers):
        # Apply RY rotations to all qubits
        for i in range(num_wires):
            qml.RY(params[layer][i], wires=wires[i])
        
        # Apply entangling CNOT gates (linear topology)
        for i in range(num_wires - 1):
            qml.CNOT(wires=[wires[i], wires[i+1]])
            
@qml.qnode(dev)
def cost_fn(params):
    hardware_efficient_ansatz(params, wires=range(qubits))
    return qml.expval(H)

# 3. Run Ideal VQE
def run_ideal_vqe():
    layers = 3 # Increased layers slightly for better expressivity
    
    # Initialize parameters randomly
    np.random.seed(42)
    params = np.random.uniform(0, 2 * np.pi, (layers, qubits), requires_grad=True)
    
    # Use Adam Optimizer as requested
    opt = qml.AdamOptimizer(stepsize=0.1)
    
    max_iterations = 200
    conv_tol = 1e-6
    
    prev_energy = 0.0
    history = []
    print("\nStarting VQE Optimization...")
    for n in range(max_iterations):
        params, energy = opt.step_and_cost(cost_fn, params)
        
        # Check for convergence
        energy_val = float(np.array(energy))
        history.append(energy_val)
        if np.abs(energy - prev_energy) < conv_tol:
            print(f"Converged at step {n}: Energy = {energy:.6f} Ha")
            break
        
        prev_energy = energy
        
        if n % 10 == 0:
            print(f"Step {n:3d}: Energy = {energy:.6f} Ha")
            
    return energy_val, history

if __name__ == "__main__":
    final_energy, _ = run_vqe()
    print(f"\nFinal Ground State Energy: {final_energy:.6f} Ha")
