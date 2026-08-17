import numpy as np
import matplotlib.pyplot as plt
from generator import initialize_lattice, metropolis_step, symmetry_reduction

def inject_gaussian_noise(grid, noise_level=1.5):
    """
    Overlays 2D Gaussian camera static N(0, noise_level^2) over the canonical binary lattice.
    Transforms discrete {-1, +1} spins into a continuous floating-point tensor.
    """
    noise = np.random.normal(loc=0.0, scale=noise_level, size=grid.shape)
    noisy_grid = grid.astype(float) + noise
    return noisy_grid

if __name__ == "__main__":
    LATTICE_SIZE = 64
    T_c = 2.269
    beta_critical = 1.0 / T_c

    # 1. Generate Clean Lattice
    print("Generating Clean Ising Lattice...")
    raw_grid = initialize_lattice(LATTICE_SIZE)
    for _ in range(100):
        raw_grid = metropolis_step(raw_grid, beta=beta_critical)

    # 2. Standardize via Symmetry Reduction
    clean_canonical = symmetry_reduction(raw_grid)

    # 3. Corrupt with Heavy Gaussian Noise
    print("Injecting Gaussian Hardware Noise (scale = 1.5)...")
    noisy_canonical = inject_gaussian_noise(clean_canonical, noise_level=1.0)

    # 4. Render Visual Side-by-Side Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(clean_canonical, cmap='gray_r')
    axes[0].set_title("Clean Canonical Lattice (Carlson Z2 x D4)")
    axes[0].axis('off')

    axes[1].imshow(noisy_canonical, cmap='magma')
    axes[1].set_title("Corrupted Experimental Data (Gaussian Static)")
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()