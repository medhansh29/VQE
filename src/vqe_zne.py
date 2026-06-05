import pennylane as qml
from pennylane import numpy as np
from src.vqe_baseline import H, qubits

# 1. Setup the Device
dev_noisy = qml.device("default.mixed", wires=qubits)

current_energies = [] # Define at module level to fix linter scoping warning

# Noise probabilities (same as Phase 2)
p_single = 0.001
p_two = 0.01

# 2. Write the Folding Function
def folded_noisy_hardware_efficient_ansatz(params, wires, c):
    layers = params.shape[0]
    num_wires = len(wires)
    
    num_pairs = (c - 1) // 2

    for layer in range(layers):
        # Apply single-qubit gates
        for i in range(num_wires):
            # Base gate G
            qml.RY(params[layer][i], wires=wires[i])
            qml.DepolarizingChannel(p_single, wires=wires[i])
            
            # Identity insertions (G^dag G)
            for _ in range(num_pairs):
                # G^dag
                qml.RY(-params[layer][i], wires=wires[i])
                qml.DepolarizingChannel(p_single, wires=wires[i])
                # G
                qml.RY(params[layer][i], wires=wires[i])
                qml.DepolarizingChannel(p_single, wires=wires[i])
                
        # Apply two-qubit gates
        for i in range(num_wires - 1):
            # Base gate G
            qml.CNOT(wires=[wires[i], wires[i+1]])
            qml.DepolarizingChannel(p_two, wires=wires[i])
            qml.DepolarizingChannel(p_two, wires=wires[i+1])
            
            # Identity insertions (G^dag G)
            for _ in range(num_pairs):
                # G^dag (CNOT is its own inverse)
                qml.CNOT(wires=[wires[i], wires[i+1]])
                qml.DepolarizingChannel(p_two, wires=wires[i])
                qml.DepolarizingChannel(p_two, wires=wires[i+1])
                # G
                qml.CNOT(wires=[wires[i], wires[i+1]])
                qml.DepolarizingChannel(p_two, wires=wires[i])
                qml.DepolarizingChannel(p_two, wires=wires[i+1])

# 3. Calculate Richardson Weights
def get_richardson_weights(c_values):
    weights = []
    for j, c_j in enumerate(c_values):
        weight = 1.0
        for m, c_m in enumerate(c_values):
            if m != j:
                weight *= c_m / (c_j - c_m)
        weights.append(weight)
    return weights

c_values = [1, 3, 5]
weights = get_richardson_weights(c_values)
print(f"Computed Richardson Weights for c={c_values}: {weights}")

# 4. Create QNodes for each scale factor
def create_qnode(c_val):
    @qml.qnode(dev_noisy)
    def node(params):
        folded_noisy_hardware_efficient_ansatz(params, wires=range(qubits), c=c_val)
        return qml.expval(H)
    return node

qnodes = [create_qnode(c) for c in c_values]

def mitigated_cost_fn(params):
    # Evaluate the noisy folded circuits
    energies = [node(params) for node in qnodes]
    
    # Store the individual energies globally just for printing purposes
    global current_energies
    current_energies = energies
    
    # Richardson extrapolation (linear combination)
    extrapolated_energy = sum(w * e for w, e in zip(weights, energies))
    return extrapolated_energy

# 5. Run Mitigated VQE
def run_zne_vqe():
    layers = 3
    
    # Same seed and initialization
    np.random.seed(42)
    params = np.random.uniform(0, 2 * np.pi, (layers, qubits), requires_grad=True)
    
    opt = qml.AdamOptimizer(stepsize=0.1)
    max_iterations = 200
    conv_tol = 1e-6
    
    prev_energy = 0.0
    history_zne = []
    history_e1 = []
    history_e3 = []
    history_e5 = []
    final_e1, final_e3, final_e5 = None, None, None
    print("\nStarting ZNE VQE Optimization...")
    for n in range(max_iterations):
        params, energy = opt.step_and_cost(mitigated_cost_fn, params)
        
        # current_energies is updated by the cost_fn call above
        e1, e3, e5 = [float(getattr(e, '_value', e)) for e in current_energies]
        energy_val = float(np.array(energy))
        
        history_zne.append(energy_val)
        history_e1.append(e1)
        history_e3.append(e3)
        history_e5.append(e5)
        
        if np.abs(energy - prev_energy) < conv_tol:
            print(f"Converged at step {n}: ZNE = {energy:.6f} Ha | E(1)={e1:.6f}, E(3)={e3:.6f}, E(5)={e5:.6f}")
            final_e1, final_e3, final_e5 = e1, e3, e5
            break
        
        prev_energy = energy
        final_e1, final_e3, final_e5 = e1, e3, e5
        
        if n % 10 == 0:
            print(f"Step {n:3d}: ZNE = {energy:.6f} Ha | E(1)={e1:.6f}, E(3)={e3:.6f}, E(5)={e5:.6f}")
            
    return energy_val, history_zne, history_e1, history_e3, history_e5, (final_e1, final_e3, final_e5)

if __name__ == "__main__":
    print(f"Ideal Baseline Energy (Phase 1): -0.889286 Ha")
    print(f"Noisy Energy (Phase 2):          -0.686288 Ha")
    zne_energy, *_ = run_zne_vqe()
    print(f"\nFinal Mitigated Ground State Energy: {zne_energy:.6f} Ha")
