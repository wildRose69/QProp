#!/usr/bin/env python3
"""
================================================================================
QPROP - GENERALIZED N-DIMENSIONAL QUANTUM DYNAMICS ENGINE (GPU)
================================================================================
"""

import sys
import os
import importlib.util
import yaml
import numpy as np
import matplotlib.pyplot as plt

try:
    import cupy as cp
    import cupyx.scipy.fft as cufft
    print(">>> GPU DETECTED: Using CuPy + cuFFT.")
except ImportError:
    print(">>> ERROR: CuPy not found. This framework requires a GPU.")
    sys.exit(1)

def load_config(yaml_path):
    with open(yaml_path, 'r') as file:
        return yaml.safe_load(file)

def load_user_model(model_path, config):
    spec = importlib.util.spec_from_file_location("user_model", model_path)
    user_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(user_module)
    return user_module.QuantumModel(config, cp)

def run_simulation(config_path, model_path):
    # --- 1. SETUP ---
    config = load_config(config_path)
    OUTPUT_DIR = config['simulation']['output_dir']
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    n_states = config['states']['num_states']
    state_names = config['states'].get('state_names', [f"State_{i}" for i in range(n_states)])
    
    DT = config['simulation']['dt']
    TOTAL_TIME = config['simulation']['time_total']
    NUM_STEPS = int(TOTAL_TIME / DT)
    SAVE_EVERY = config['simulation']['save_every']

    # --- 2. DYNAMIC GRID GENERATION (N-Dimensional) ---
    print("\n--- Initializing N-Dimensional Grids ---")
    x_arrays = []
    k_arrays = []
    dx_list = []
    
    for ax in config['grid']:
        dx = (ax['max'] - ax['min']) / (ax['points'] - 1)
        dx_list.append(dx)
        x_arrays.append(cp.linspace(ax['min'], ax['max'], ax['points']))
        k_arrays.append(2.0 * cp.pi * cp.fft.fftfreq(ax['points'], dx))
        print(f"Axis '{ax['name']}': {ax['points']} pts, range [{ax['min']}, {ax['max']}]")

    dV = np.prod(dx_list)
    grid_shape = tuple(ax['points'] for ax in config['grid'])
    N_pts = np.prod(grid_shape)
    
    grids = cp.meshgrid(*x_arrays, indexing='ij')
    K_grids = cp.meshgrid(*k_arrays, indexing='ij')

    # --- 3. LOAD USER MODEL & OPERATORS ---
    print("\n--- Loading User Model ---")
    model = load_user_model(model_path, config)
    
    T_k = model.build_kinetic_energy(grids, K_grids)
    V_mat = model.build_potential_matrix(grids)
    Psi = model.build_initial_wavepacket(grids)
    cap_array = model.build_cap(grids)

    Prop_T_half = cp.exp(-1.0j * T_k * (DT / 2.0))
    del K_grids, k_arrays

    # Normalize Initial Wavepacket
    norm_sq = 0.0
    for i in range(n_states):
        norm_sq += float(cp.sum(cp.abs(Psi[i])**2)) * dV
    for i in range(n_states):
        Psi[i] /= np.sqrt(norm_sq)

    # --- 4. PRE-CALCULATE PROPAGATOR ---
    print("\n--- Diagonalizing NxN Potential Matrix (Chunked) ---")
    V_flat = V_mat.reshape(N_pts, n_states, n_states)
    w = cp.zeros((N_pts, n_states), dtype=cp.float64)
    v = cp.zeros((N_pts, n_states, n_states), dtype=cp.complex128)
    
    chunk_size = 200000
    for i in range(0, N_pts, chunk_size):
        end = min(i + chunk_size, N_pts)
        w[i:end], v[i:end] = cp.linalg.eigh(V_flat[i:end])

    exp_w = cp.exp(-1.0j * w * DT)

    # Reconstruct U = v * exp(-iw) * v^dagger
    U_pot = [[cp.zeros(grid_shape, dtype=cp.complex128) for _ in range(n_states)] for _ in range(n_states)]
    for i in range(n_states):
        for j in range(n_states):
            U_ij_flat = cp.sum(v[:, i, :] * exp_w * cp.conj(v[:, j, :]), axis=1)
            U_pot[i][j] = U_ij_flat.reshape(grid_shape)

    del V_mat, V_flat, w, v, exp_w
    
    if cap_array is not None:
        Prop_CAP = cp.exp(cap_array * DT)
    else:
        Prop_CAP = None

    # --- 5. MAIN PROPAGATION LOOP ---
    print("\n" + "="*60)
    print("Starting Generalized Wavepacket Propagation...")
    print("="*60)

    times = []
    pop_history = {name: [] for name in state_names}
    dissoc_history = []

    for step in range(NUM_STEPS + 1):
        t_curr = step * DT
        
        # Output Analysis
        if step % SAVE_EVERY == 0:
            times.append(t_curr)
            total_pop = 0.0
            pops_str = ""
            
            for i in range(n_states):
                pop = float(cp.sum(cp.abs(Psi[i])**2)) * dV
                pop_history[state_names[i]].append(pop)
                total_pop += pop
                pops_str += f"{state_names[i]}={pop:.4f} "
                
            dissoc = 1.0 - total_pop
            dissoc_history.append(dissoc)
            t_fs = t_curr * 0.02419
            
            print(f"Step {step:5d} | t={t_fs:6.1f} fs | {pops_str}| Diss={dissoc:.4f}")

            if len(grid_shape) >= 2:
                axes_to_sum = tuple(a for a in range(len(grid_shape)) if a != 1)
                dens_1D = [cp.asnumpy(cp.sum(cp.abs(Psi[i])**2, axis=axes_to_sum)) * (dV / dx_list[1]) for i in range(n_states)]
                data_1d = np.column_stack([cp.asnumpy(x_arrays[1])] + dens_1D)
                header = f"Axis_1 " + " ".join([f"Dens_{name}" for name in state_names])
                np.savetxt(os.path.join(OUTPUT_DIR, f"dens_1D_step_{step:05d}.dat"), data_1d, header=header, fmt="%.6f")

        if step == NUM_STEPS:
            break

        # --- Split-Operator Propagation ---
        for i in range(n_states):
            Psi[i] = cufft.ifftn(cufft.fftn(Psi[i]) * Prop_T_half)

        Psi_new = [cp.zeros_like(Psi[i]) for i in range(n_states)]
        for i in range(n_states):
            for j in range(n_states):
                Psi_new[i] += U_pot[i][j] * Psi[j]
        Psi = Psi_new

        if Prop_CAP is not None:
            for i in range(n_states):
                Psi[i] *= Prop_CAP

        for i in range(n_states):
            Psi[i] = cufft.ifftn(cufft.fftn(Psi[i]) * Prop_T_half)

    # --- 6. SAVE FINAL RESULTS ---
    print("\nSaving final population graphs...")
    fig, ax = plt.subplots(figsize=(10, 6))
    for name in state_names:
        ax.plot(times, pop_history[name], lw=2, label=name)
    ax.plot(times, dissoc_history, 'k:', lw=2, label='Absorbed (CAP)')
    
    ax.set_xlabel("Time (a.u.)")
    ax.set_ylabel("Population")
    ax.set_title(f"State Populations ({len(grid_shape)}D Grid, {n_states} States)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    plt.savefig(os.path.join(OUTPUT_DIR, "populations.png"), dpi=150)
    plt.close()

    print(f"Results saved to {OUTPUT_DIR}/")
    print("Engine Finished Successfully.")

if __name__ == "__main__":
    CONFIG_FILE = "config.yaml"
    MODEL_FILE = "user_model.py"
    
    if not os.path.exists(CONFIG_FILE) or not os.path.exists(MODEL_FILE):
        print(f"Please ensure {CONFIG_FILE} and {MODEL_FILE} exist in this directory.")
        sys.exit(1)
        
    run_simulation(CONFIG_FILE, MODEL_FILE)
