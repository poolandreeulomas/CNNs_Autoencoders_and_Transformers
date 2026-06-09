g# Ex4 - Machine Learning Lab Exercise 4

**Course:** Machine Learning for Engineers  
**Due:** 12 June 2026

This repository contains the fourth exercise covering **Convolutional Neural Networks (CNNs)**, **Recurrent Neural Networks (RNNs)**, and **Autoencoders** using JAX / Flax NNX.

## Project Structure

| File | Description |
|------|-------------|
| `Ex4.ipynb` | Main Jupyter notebook with all exercise solutions |
| `input_output.py` | Toy examples for understanding CNN input-output relations (4.1.1 setup) |
| `multiheadattention_class.py` | Multi-Head Attention module skeleton (Flax NNX) |
| `custom_sampling_layer.py` | Reparameterization trick sampling layer (Flax NNX) |
| `problem_skeleton_flax_keras_like_2.py` | Skeleton with DataModule, Model wrapper, etc. |
| `template_pixel_map_generation.py` | Template for pixel-map generation task |
| `test_series.csv` / `train_series.csv` | Time series datasets (RNN task) |
| `bike.png` / `edges.png` | Input images for convolutional filter visualization |
| `attention_is_all_you_need_paper.pdf` | Reference paper for attention mechanism |
| `ex4-3.pdf` | Additional exercise sheet |

## Setup

### Prerequisites

- Python 3.11+
- `uv` (fast Python package manager)

### Creating the Virtual Environment

```bash
# Create the virtual environment
uv venv .venv

# Activate it (Windows)
.venv\Scripts\activate

# Install dependencies
uv pip install jax jaxlib flax tensorflow Pillow matplotlib numpy ipykernel -p .venv
```

### Jupyter Kernel Registration

After installing `ipykernel` in the virtual environment, register the kernel so VS Code can detect it:

```bash
.venv\Scripts\python -m ipykernel install --user --name=ex4-env --display-name="Python (.venv) Ex4"
```

Then open `Ex4.ipynb` and select **"Python (.venv) Ex4"** from the kernel dropdown (top-right corner).

## Exercises Overview

### Problem 4.1 - Convolutional Neural Networks (25%)

- **4.1.1** - Derive analytical input-output relations for 1D/2D convolutional layers
- **4.1.2** - Backpropagation through convolutional layers (gradient derivation)
- **4.1.3** - Implement a single 2D convolutional layer and apply Sobel filters to images

### Problem 4.2 - CNN for MNIST (25%)

- **4.2.1** - Baseline: SVM with RBF kernel on MNIST
- **4.2.2** - CNN with two convolutional layers outperforming the SVM baseline
- **4.2.3** - Report number of free parameters per layer
- **4.2.4** - Visualize misclassified samples
- **4.2.5** - Visualize learned filters from the first convolutional layer

### Problem 4.3 - RNN / LSTM for Time Series (25%)

- **4.3.1** - Gradient derivation for RNNs
- **4.3.2** - LSTM forward pass implementation
- **4.3.3** - LSTM for time series forecasting (look-back=1)
- **4.3.4** - LSTM for time series forecasting (look-back=3)
- **4.3.5** - Pixel-by-pixel image generation with LSTM
- **4.3.6** - Analyze Vanilla RNN gradient flow and LSTM improvement

### Problem 4.4 - Autoencoders (25%)

- **4.4.1** - Autoencoder with convolutional layers
- **4.4.2** - Comparison with PCA-based compression
- **4.4.3** - Denoising autoencoder
- **4.4.4** - Variational Autoencoder (VAE) with KL divergence

## Key Outputs

Generated plots are saved as PNG files:

| File | Description |
|------|-------------|
| `4.1.2_*.png` | Sobel filter outputs on bike and edges images |
| `4.2.1.png` | Random MNIST samples by class |
| `4.2.4_*.png` | Misclassified test samples |
| `4.2.5_*.png` | Learned convolutional filters |
| `4.3.3_*.png` to `4.3.6_*.png` | LSTM / RNN time series results |
| `4.4.1.png` | Autoencoder reconstructions |

## Dependencies

- `jax` / `jaxlib` - High-performance numerical computing
- `flax` - Neural network library for JAX (NNX API)
- `tensorflow` / `keras` - Used for input-output relation examples
- `Pillow` - Image loading and processing
- `matplotlib` - Plotting and visualization
- `numpy` - Array operations
- `scikit-learn` - SVM baseline, train/test split, metrics
- `optax` - Gradient processing and optimization
- `ipykernel` - Jupyter kernel support