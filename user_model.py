"""
USER MODEL TEMPLATE
Define your Kinetic Energy, Diabatic Potentials, Couplings, and Initial Wavepacket.
"""
import numpy as np

class QuantumModel:
    def __init__(self, config, cp_module):
        """
        config: The parsed YAML dictionary.
        cp_module: The CuPy module passed by the engine.
        """
        self.config = config
        self.cp = cp_module
        self.n_states = config['states']['num_states']

    def build_kinetic_energy(self, x_grids, k_grids):
        """
        Defines the Kinetic Energy Operator (T) in momentum space.
        x_grids: List of spatial CuPy meshgrids
        k_grids: List of momentum CuPy meshgrids
        Returns: A CuPy array representing T(k)
        """
        cp = self.cp
        kr, kR, kgamma = k_grids[0], k_grids[1], k_grids[2]
        
        # Define reduced masses for the chosen coordinate system (e.g., Jacobi)
        mu_r = 14583.0      # O-O stretch reduced mass in a.u.
        mu_R = 21874.0      # O to O2 center-of-mass reduced mass in a.u.
        mu_gamma = 50000.0  # Effective angular mass
        
        # Construct the diagonal momentum-space kinetic energy operator
        T_k = (kr**2)/(2.0 * mu_r) + (kR**2)/(2.0 * mu_R) + (kgamma**2)/(2.0 * mu_gamma)
        
        return T_k

    def build_potential_matrix(self, grids):
        """
        Builds the N-State diabatic potential matrix.
        Returns: A CuPy array of shape (*grid_shape, n_states, n_states)
        """
        cp = self.cp
        r, R, gamma = grids[0], grids[1], grids[2]
        grid_shape = r.shape

        V = cp.zeros((*grid_shape, self.n_states, self.n_states), dtype=cp.float64)

        # Diagonal potentials (Toy harmonic oscillators)
        V[..., 0, 0] = 0.05 * (r - 2.0)**2 + 0.05 * (R - 3.0)**2  
        V[..., 1, 1] = 0.05 * (r - 2.0)**2 + 0.05 * (R - 3.0)**2 + 0.10 
        V[..., 2, 2] = 0.05 * (r - 2.0)**2 + 0.05 * (R - 3.0)**2 + 0.15 
        V[..., 3, 3] = 0.02 * (r - 2.0)**2 + cp.exp(-1.0 * (R - 2.5))   

        # Off-diagonal couplings
        coupling_BR = 0.01 * cp.exp(-((R - 3.5)**2) / 0.5)
        V[..., 2, 3] = coupling_BR
        V[..., 3, 2] = coupling_BR 

        return V

    def build_cap(self, grids):
        """
        Builds the Complex Absorbing Potential (CAP).
        Returns an imaginary scalar field (or None if no CAP).
        """
        cp = self.cp
        R = grids[1] 
        CAP_BOUNDARY = 16.5
        CAP_STRENGTH = 0.05
        
        W_imag = -CAP_STRENGTH * (R - CAP_BOUNDARY)**2 * (R > CAP_BOUNDARY)
        return W_imag

    def build_initial_wavepacket(self, grids):
        """
        Constructs the initial wavepacket across the N states.
        Returns: A list of N CuPy arrays of shape grid_shape.
        """
        cp = self.cp
        r, R, gamma = grids[0], grids[1], grids[2]
        grid_shape = r.shape

        Psi = [cp.zeros(grid_shape, dtype=cp.complex128) for _ in range(self.n_states)]

        # Gaussian wavepacket on State 2 (B state)
        r0, R0, gamma0 = 2.42, 3.16, 2.38
        sr, sR, sgamma = 0.10, 0.10, 0.12

        Psi_B = cp.exp(-(r - r0)**2 / (4*sr**2)) * \
                cp.exp(-(R - R0)**2 / (4*sR**2)) * \
                cp.exp(-(gamma - gamma0)**2 / (4*sgamma**2))
        
        Psi[2] = Psi_B 

        return Psi
