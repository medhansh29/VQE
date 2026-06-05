import pennylane as qml
from pennylane import numpy as np
from src.vqe_baseline import H, qubits

# 1. Change the Device
# We must use default.mixed to simulate density matrices and apply noisy channels
dev_noisy = qml.device("default.mixed", wires=qubits)

# 2. Add the Noise Model
# Realistic noise distribution: 0.1% for single-qubit gates, 1% for two-qubit gates
p_single = 0.001
p_two = 0.01

def noisy_hardware_efficient_ansatz(params, wires):
    """
    Custom Hardware Efficient Ansatz using RY and CNOT gates,
    but with depolarizing channels added after each gate to simulate hardware noise.
    """
    layers = params.shape[0]
    num_wires = len(wires)
    
    for layer in range(layers):
        # Apply RY rotations with single-qubit noise
        for i in range(num_wires):
            qml.RY(params[layer][i], wires=wires[i])
            qml.DepolarizingChannel(p_single, wires=wires[i])
        
        # Apply entangling CNOT gates with two-qubit noise
        for i in range(num_wires - 1):
            qml.CNOT(wires=[wires[i], wires[i+1]])
            # Apply depolarizing noise to the two qubits involved in the CNOT
            qml.DepolarizingChannel(p_two, wires=wires[i])
            qml.DepolarizingChannel(p_two, wires=wires[i+1])

@qml.qnode(dev_noisy)
def noisy_cost_fn(params):
    noisy_hardware_efficient_ansatz(params, wires=range(qubits))
    return qml.expval(H)

# 3. Run Noisy VQE
def run_noisy_vqe():
    layers = 3 
    
    # Initialize parameters randomly (same seed as Phase 1 for fairness)
    np.random.seed(42)
    params = np.random.uniform(0, 2 * np.pi, (layers, qubits), requires_grad=True)
    
    opt = qml.AdamOptimizer(stepsize=0.1)
    
    max_iterations = 200
    conv_tol = 1e-6
    
    prev_energy = 0.0
    history = []
    print("\nStarting Noisy VQE Optimization...")
    for n in range(max_iterations):
        params, energy = opt.step_and_cost(noisy_cost_fn, params)
        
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
    print(f"Ideal Baseline Energy (Phase 1): -0.889286 Ha")
    noisy_energy, _ = run_noisy_vqe()
    print(f"\nFinal Noisy Ground State Energy: {noisy_energy:.6f} Ha")
