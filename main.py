import os
import matplotlib.pyplot as plt
import numpy as np
from src.vqe_baseline import run_ideal_vqe
from src.vqe_noisy import run_noisy_vqe
from src.vqe_zne import run_zne_vqe, c_values

def main():
    print("--- Running Phase 1: Ideal VQE ---")
    ideal_energy, ideal_history = run_ideal_vqe()
    print(f"Ideal Baseline: {ideal_energy:.6f} Ha")
    
    print("\n--- Running Phase 2: Noisy VQE ---")
    noisy_energy, noisy_history = run_noisy_vqe()
    print(f"Noisy Energy: {noisy_energy:.6f} Ha")
    
    print("\n--- Running Phase 3: ZNE VQE ---")
    zne_energy, zne_history, h_e1, h_e3, h_e5, final_e = run_zne_vqe()
    print(f"ZNE Energy: {zne_energy:.6f} Ha")
    final_e1, final_e3, final_e5 = final_e
    
    # --- Visualization ---
    os.makedirs("data", exist_ok=True)
    print("\nGenerating visualisations in the data/ folder...")
    
    # 1. The "Hero" Plot: The Extrapolation Curve
    plt.figure(figsize=(8, 6))
    c_vals = [1, 3, 5]
    e_vals = [final_e1, final_e3, final_e5]
    
    # Fit quadratic curve for dashed line
    poly_coeffs = np.polyfit(c_vals, e_vals, 2)
    poly = np.poly1d(poly_coeffs)
    c_range = np.linspace(0, 5.5, 100)
    
    plt.scatter(c_vals, e_vals, color='blue', label='Folded Evaluations', s=100)
    plt.plot(c_range, poly(c_range), 'b--', label='Quadratic Fit')
    plt.scatter([0], [zne_energy], color='red', marker='*', s=200, label='Extrapolated (ZNE)')
    plt.axhline(ideal_energy, color='green', linestyle=':', linewidth=2, label='Ideal Baseline')
    
    plt.xlabel("Noise Scale Factor (c)")
    plt.ylabel("Energy (Ha)")
    plt.title("Zero-Noise Extrapolation Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("data/extrapolation_curve.png", dpi=300)
    plt.close()
    
    # 2. The VQE Convergence Landscape
    plt.figure(figsize=(10, 6))
    steps = range(len(zne_history))
    plt.plot(steps, zne_history, 'r-', linewidth=2, label='ZNE Mitigated Energy')
    plt.plot(steps, h_e1, 'c-', alpha=0.6, label='E(c=1)')
    plt.plot(steps, h_e3, 'm-', alpha=0.6, label='E(c=3)')
    plt.plot(steps, h_e5, 'y-', alpha=0.6, label='E(c=5)')
    plt.axhline(ideal_energy, color='green', linestyle='--', linewidth=2, label='Ideal Baseline')
    
    plt.xlabel("Optimization Step")
    plt.ylabel("Energy (Ha)")
    plt.title("VQE Convergence Landscape")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("data/convergence_landscape.png", dpi=300)
    plt.close()
    
    # 3. The Absolute Error Bar Chart
    unmitigated_error = abs(noisy_energy - ideal_energy)
    mitigated_error = abs(zne_energy - ideal_energy)
    error_reduction = unmitigated_error / mitigated_error if mitigated_error > 0 else float('inf')
    
    plt.figure(figsize=(6, 6))
    bars = plt.bar(['Unmitigated Error\n(Noisy)', 'Mitigated Error\n(ZNE)'], 
                   [unmitigated_error, mitigated_error], 
                   color=['salmon', 'lightgreen'])
                   
    plt.ylabel("Absolute Error to Ideal (Ha)")
    plt.title(f"ZNE Error Reduction\n(Mitigation Factor: {error_reduction:.1f}x)")
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.005, f"{yval:.6f}", va='bottom', ha='center')
        
    plt.grid(axis='y', alpha=0.3)
    plt.ylim(0, max(unmitigated_error, mitigated_error) * 1.2)
    plt.savefig("data/absolute_error.png", dpi=300)
    plt.close()
    
    print("Visualizations saved successfully!")

if __name__ == "__main__":
    main()
