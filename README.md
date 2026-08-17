# Noisy Ising Nematic Extractor
**Computational Physics Data Pipeline: Generation, Corruption, and Recovery**

![Extracted Output](Figure_1.png)

## Overview
This repository contains a computational pipeline for the generation, corruption, and recovery of stochastic physical model. It is designed to model electronic pattern formation and test the limits of differential operators under heavy signal noise.

### Reference & Inspiration:
 This architecture was inspired by the data preprocessing and domain extraction frameworks applied to strongly correlated materials like VO2, as detailed by Professor E. W. Carlson's group: Deep learning Hamiltonians from disordered image data in quantum materials (Physical Review B, 2023). https://doi.org/10.1103/PhysRevB.107.205121

 ## Algorithmic Pipeline
 ### 1.MCMC Generator & Symmetry Reduction (generator.py)
Executes canonical ensemble simulations of the two-dimensional Ising model, generating critical configurations of phase domains. Simultaneously implements Z2 x D4 symmetry reduction.

### 2. Gaussian Corruptor (corruptor.py)
Simulates severe instrumental noise by overlaying continuous 2D Gaussian static directly over the discrete canonical lattice.

### 3. Filter Diagnostics (laplacian_test.py)
 Deploys classical discrete Laplacian operators to test edge-detection limits, demonstrating catastrophic failure under high-frequency noise amplification. Successfully recovers the underlying physical domain structure utilizing an optimized 5 x 5 spatial averaging filter. 

## Tech Stack
 1. Python 3.x
 2. NumPy (Data vectorization and MCMC arrays)
 3. SciPy (signal processing and spatial convolutions)
 4. Matplotlib (Scientific Visualization)
