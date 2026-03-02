# QProp
**Generalized N-Dimensional Quantum Dynamics Engine (GPU)** **Author:** Spondon Sarma

## Overview
**QProp** is a highly modular, GPU-accelerated Python framework for solving the exact Time-Dependent Schrödinger Equation (TDSE) using the Split-Operator method. Designed for flexibility, it allows researchers to define arbitrary degrees of freedom and an arbitrary number of coupled electronic states without needing to hardcode complex mathematical propagators.

By leveraging **CuPy** and **cuFFT**, QProp natively evaluates exact nonadiabatic transitions across multi-state potential energy surfaces at lightning-fast speeds on modern NVIDIA GPUs.

## Code Structure
The framework isolates the physics from the math, making it completely generalizable. It relies on three main files:

1. **`config.yaml`**: The user-defined configuration file. Here you specify the dimensionality of your system, grid parameters (min, max, points), reduced masses, time steps, and the number of electronic states.
2. **`user_model.py`**: The physics definition template. You write a simple Python class here to define your diagonal diabatic potentials, off-diagonal couplings, complex absorbing potentials (CAP), and the shape of your initial wavepacket. 
3. **`quantum_engine.py`**: The core solver. It reads the configuration, loads your model, dynamically generates the $N$-dimensional spatial/momentum arrays, handles the batched exact matrix diagonalization, and propagates the wavepacket.

## How to Run
Ensure you have `numpy`, `matplotlib`, `pyyaml`, and `cupy` installed in your Python environment.
1. Define your system in `config.yaml` and `user_model.py`.
2. Run the engine:
   ```bash
   python3 quantum_engine.py
   
Outputs, including state populations and 1D projected densities, will be automatically saved to the directory specified in your configuration file.
