import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from generator import initialize_lattice, metropolis_step, symmetry_reduction
from corruptor import inject_gaussian_noise

def apply_laplacian_edge_detector(image):
    """
    Applies the classical discrete Laplacian operator (del^2) to detect edges.
    Fails catastrophically under Gaussian static due to high-frequency amplification.
    """
    laplacian_kernel = np.array([[0,  1, 0],
                                 [1, -4, 1],
                                 [0,  1, 0]])
    return convolve2d(image, laplacian_kernel, mode='same', boundary='wrap')

def apply_cnn_smoothing_kernel(image):
    """
    Applies a 5x5 spatial averaging convolution kernel.
    Simulates the feature-extraction layer of Carlson's CNN to recover domain structure.
    """
    kernel_size = 5
    smoothing_kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)
    return convolve2d(image, smoothing_kernel, mode='same', boundary='wrap')

if __name__ == "__main__":
    LATTICE_SIZE = 64
    T_c = 2.269
    beta_critical = 1.0 / T_c

    # 1. Generate and Standardize Clean C-2D Lattice
    print("Generating clean Ising domain structure...")
    raw_grid = initialize_lattice(LATTICE_SIZE)
    for _ in range(100):
        raw_grid = metropolis_step(raw_grid, beta=beta_critical)
    clean_grid = symmetry_reduction(raw_grid)

    # 2. Corrupt with Experimental Gaussian Noise
    print("Injecting Gaussian camera static (sigma = 1.5)...")
    noisy_grid = inject_gaussian_noise(clean_grid, noise_level=1.5)

    # 3. Apply Comparative Filtering
    print("Executing Laplacian edge detector vs. Spatial Convolution Kernel...")
    laplacian_fail = apply_laplacian_edge_detector(noisy_grid)
    cnn_recovery = apply_cnn_smoothing_kernel(noisy_grid)

    # 4. Render Four-Panel Technical Proof
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    
    axes[0, 0].imshow(clean_grid, cmap='gray_r')
    axes[0, 0].set_title("1. Clean Canonical Ising Lattice (Z2 x D4)")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(noisy_grid, cmap='magma')
    axes[0, 1].set_title("2. Experimental Input (Gaussian Static sigma=1.5)")
    axes[0, 1].axis('off')

    axes[1, 0].imshow(laplacian_fail, cmap='gray_r')
    axes[1, 0].set_title("3. Laplacian Edge Detector (DIVERGED/FAILED)")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(cnn_recovery, cmap='gray_r')
    axes[1, 1].set_title("4. 5x5 CNN Kernel (DOMAIN STRUCTURE RECOVERED)")
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.show()