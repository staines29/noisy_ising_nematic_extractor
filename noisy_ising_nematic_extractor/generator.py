import numpy as np
import matplotlib.pyplot as plt

def initialize_lattice(size=64):
    """
    Create a 2D matrix
    Values are strictly binary: -1 (insulator/white) and +1 (metal/black).
    """
    grid = np.random.choice([-1, 1], size=(size, size))
    return grid

def metropolis_step(grid, beta, J=1.0, h=0.0):
    """
    Executes one Markov Chain Monte Carlo (MCMC) sweep over the lattice.
    1. Randomly selects a lattice site (i, j).
    2. Computes the energy change (Delta E) if the spin at (i, j) were to flip.
    3. Applies the Metropolis acceptance criterion to decide whether to flip the spin.
    """
    N = grid.shape[0]  # Assigns number of rows to N
    for _ in range(N * N):
        # 1. Random coordinate selection
        i = np.random.randint(0, N)
        j = np.random.randint(0, N)
        
        # 2. Vectorized neighbor survey (periodic boundary conditions)
        spin = grid[i, j]
        nb_sum = (grid[(i - 1) % N, j] + # north 
                  grid[(i + 1) % N, j] + # south
                  grid[i, (j - 1) % N] + # west
                  grid[i, (j + 1) % N])  # east
        
        # 3. Cost Function (Delta E)
        delta_E = 2 * J * spin * nb_sum + 2 * h * spin
        
        # 4. Metropolis Acceptance Rule
        if delta_E < 0:
            grid[i, j] *= -1
        elif np.random.rand() < np.exp(-delta_E * beta):
            grid[i, j] *= -1
            
    return grid

def symmetry_reduction(grid):
    """
    Applies Z2 x D4 symmetry reduction to the lattice.
    1. Z2 Spin Symmetry: Force majority positive (metallic).    
    """
    reduced_grid = grid.copy()
    N = reduced_grid.shape[0]
    half_N = N // 2
    
    # Rule 1: Z2 Spin Symmetry (Force majority positive)
    if np.sum(reduced_grid) < 0:
        reduced_grid *= -1
        
    # Project to [0, 1] binary mass for spatial density evaluation
    binary_mass = (reduced_grid + 1) / 2

    # Calculate initial quadrant masses
    q_top_left  = np.sum(binary_mass[0:half_N, 0:half_N])
    q_top_right = np.sum(binary_mass[0:half_N, half_N:N])
    q_bot_right = np.sum(binary_mass[half_N:N, half_N:N])
    q_bot_left  = np.sum(binary_mass[half_N:N, 0:half_N])
    
    print("\n--- MATRIX TELEMETRY (PRE-ROTATION) ---")
    print(f"Top-Left (CS Index [0,0])     : {q_top_left}")
    print(f"Top-Right (CS Index [0,1])    : {q_top_right}")
    print(f"Bottom-Left (CS Index [1,0])  : {q_bot_left}")
    print(f"Bottom-Right (CS Index [1,1]) : {q_bot_right}")

    # Rule 2: D4 Rotation (Force maximum metallic weight into Top-Left Quadrant)
    quads = [q_top_left, q_top_right, q_bot_right, q_bot_left]
    max_quad_idx = np.argmax(quads)

    reduced_grid = np.rot90(reduced_grid, k=max_quad_idx)
    binary_mass = np.rot90(binary_mass, k=max_quad_idx)
    
    # Rule 3: Transpose (Force Top-Right > Bottom-Left density)
    q_tr_new = np.sum(binary_mass[0:half_N, half_N:N])
    q_bl_new = np.sum(binary_mass[half_N:N, 0:half_N])
    
    print("\n--- MATRIX TELEMETRY (POST-ROTATION, PRE-TRANSPOSE) ---")
    print(f"Heaviest Mass Anchored Top-Left : {np.sum(binary_mass[0:half_N, 0:half_N])}")
    print(f"Current Top-Right               : {q_tr_new}")
    print(f"Current Bottom-Left             : {q_bl_new}")
    
    if q_bl_new > q_tr_new:
        print(">> EXECUTING TRANSPOSE: Bottom-Left was heavier than Top-Right.")
        reduced_grid = reduced_grid.T
        
        # Recalculate just to prove it to the logs
        binary_mass = (reduced_grid + 1) / 2
        q_tr_final = np.sum(binary_mass[0:half_N, half_N:N])
        q_bl_final = np.sum(binary_mass[half_N:N, 0:half_N])
        print(f"Final Top-Right   : {q_tr_final}")
        print(f"Final Bottom-Left : {q_bl_final}")
    else:
        print(">> NO TRANSPOSE NEEDED: Top-Right is already heavier.")
        
    return reduced_grid


# EXECUTION PIPELINE

if __name__ == "__main__":
    LATTICE_SIZE = 64
    T_c = 2.269  # Theoretical critical threshold
    beta_critical = 1.0 / T_c

    # Step 1: Initialize
    raw_grid = initialize_lattice(LATTICE_SIZE)

    # Step 2: Thermalize (Run 100 MCMC sweeps to force domain clustering)
    print("Executing 100 Metropolis-Hastings sweeps...")
    for _ in range(100):
        raw_grid = metropolis_step(raw_grid, beta=beta_critical)

    # Step 3: Standardize via Symmetry Reduction
    print("Applying Z2 x D4 Symmetry Reduction...")
    final_grid = symmetry_reduction(raw_grid)

    # Step 4: Render Visual Verification
    plt.figure(figsize=(6, 6))
    plt.imshow(final_grid, cmap='gray_r')
    plt.title("Synthetic Training Data: C-2D Ising Lattices")
    plt.axis('off')
    plt.show()