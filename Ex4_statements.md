# MLA - Exercise 4 - CNNs, RNNs, Autoencoders
**Due:** 12 June 2026

---

# Problem 4.1 (25%)

Convolutional layers are specifically designed to handle structure in the input data. As such, they are often used for processing time-series and images.

At the core of convolutional layers is the concept of **weight sharing**. The weights are reused for consecutive inputs. The weights are collected in a filter \(w\), which is slid along the input \(x\) to generate the output \(z\).

## 4.1.1

The input-output relation of a 1D convolutional layer consisting of a single filter \(w\), with a one-channel input \(x\) and a linear activation function is

\[
z_k = a_k =
\sum_{m=0}^{M-1} w_m \cdot x_{k+m} + b
\]

Download the file `input_output.py` from TUWEL and get familiar with the concept of multi-channel inputs and multiple filters by examining the JAX / Flax NNX template code and adapting the fixed weights and inputs.

Subsequently, consider the following layer configurations:

- 1D layer, nonlinear \(\sigma(\cdot)\), two filters \(w^{(0)}\) and \(w^{(1)}\), one-channel input \(x\)
- 1D layer, nonlinear \(\sigma(\cdot)\), single filter, two-channel input \(x^{(0)}\) and \(x^{(1)}\)
- 2D layer, nonlinear \(\sigma(\cdot)\), single filter \(W\), one-channel input \(X\)

Derive the respective analytical input-output relations.

What changes for a different setting of strides?

---

## 4.1.2

During backpropagation the update for a single weight \(w_m\) or input element \(x_l\) is affected by multiple output elements \(z_k\).

The gradients are

\[
\frac{\partial J}{\partial w_m}
=
\sum_k
\frac{\partial J}{\partial z_k}
\cdot
\frac{\partial z_k}{\partial w_m}
\]

\[
\frac{\partial J}{\partial x_l}
=
\sum_k
\frac{\partial J}{\partial z_k}
\cdot
\frac{\partial z_k}{\partial x_l}
\]

Consider the MSE loss function

\[
J(y,w,x)
=
\frac{1}{K}
\sum_{k=1}^{K}
(y_k-z_k)^2
\]

and find an analytical expression for the gradients above.

Assume that the input-output relation from Eq. (4.1.1) is in place.

Which mathematical operation do you obtain as the final result?

---

## 4.1.3

Implement a network consisting of a single 2D convolutional layer in JAX / Flax NNX.

Set the weights of the network manually, following the examples in `input_output.py`.

You do not need to use the Keras-like wrapper skeleton file.

Download the files:

- `bike.png`
- `edges.png`

from TUWEL and convert them into `jnp` arrays.

Use the images as inputs to your network and provide plots of the outputs for each of the filters:

\[
W^{(0)}=
\begin{bmatrix}
-1 & 0 & 1\\
-2 & 0 & 2\\
-1 & 0 & 1
\end{bmatrix}
\]

\[
W^{(1)}=
\begin{bmatrix}
-1 & -2 & -1\\
0 & 0 & 0\\
1 & 2 & 1
\end{bmatrix}
\]

Briefly describe what you see.

---

# Problem 4.2 (25%)

Implement a CNN for classification of handwritten digits from the MNIST dataset.

## Mandatory Implementation Structure

Use your modified version of:

`problem_skeleton_flax_keras_like.py`

and structure your solution using:

- DataConfig
- Config
- DataModule class
- Network (`flax.nnx.Module`)
- Model wrapper

---

## 4.2.1

Download the MNIST dataset using:

```python
X, y = fetch_openml(
    "mnist_784",
    version=1,
    return_X_y=True,
    as_frame=False
)
```

Notes:

- Dataset contains 70,000 samples
- Shape of X: `(N, 784)`
- Each row corresponds to a flattened 28×28 image

Tasks:

1. Split into training and test sets
   - test size = 0.2
   - random seed = 0

2. Plot one randomly selected sample from each class.

3. Train an SVC with:
   - RBF kernel
   - C = 1

4. Report accuracy on \(T_{test}\).

Hint:

- Normalize data first.
- If training is slow, use only first 10,000 samples from \(T_{train}\).

---

## 4.2.2

Implement and train a neural network consisting of at least:

- Two 2D convolutional layers

The model must outperform the SVC on \(T_{test}\).

You are free to choose:

- Architecture
- Optimizer
- Batch size

Requirements:

- Extract outputs from first convolutional layer
- Extract outputs from last convolutional layer

Provide plots showing:

- Training accuracy
- Test accuracy
- Training loss
- Test loss

---

## 4.2.3

Report the number of free parameters of your model.

Explain how the number is calculated for each layer.

Hint:

```python
nnx.display(your_model.network)
```

---

## 4.2.4

Select 10 samples from \(T_{test}\) that were classified incorrectly.

Tasks:

- Plot samples
- Report predicted labels

Additionally:

- Compute multiclass confusion matrix
- Interpret the results

---

## 4.2.5

Select a random sample from \(T_{test}\).

Extract outputs of:

- First convolutional layer
- Last convolutional layer

For each layer:

- Plot heatmaps
- Show up to 5 filters

Describe differences between early and late convolutional representations.

---

# Problem 4.3 (25%)

A Variational Autoencoder (VAE) consists of:

- Encoder \(q(h|x)\)
- Decoder \(p(x|h)\)

The encoder maps input \(x\) into a probabilistic latent space:

\[
q(h|x)
=
\mathcal N
(
h|x;
\mu,
\operatorname{diag}(\sigma^2)
)
\]

The decoder reconstructs:

\[
\hat{x}
\sim p(x|h)
\]

Training objective:

\[
L_{VAE}
=
L_{reconstruction}
+
L_{KL}
\]

## Mandatory Implementation Structure

Use:

- DataConfig
- Config
- DataModule class
- Networks (`flax.nnx.Module`)
- Model wrapper

---

## 4.3.1

Download MNIST and plot one randomly selected sample from each class.

---

## 4.3.2

Implement:

\[
L_{VAE}
=
L_{reconstruction}
+
L_{KL}
\]

Use MSE reconstruction loss:

\[
L_{reconstruction}
=
\frac{1}{B}
\sum_{b=1}^{B}
\sum_{k=1}^{P}
(x_k^{(b)}-\hat{x}_k^{(b)})^2
\]

KL regularization:

\[
L_{KL}
=
\frac12
\sum_{i=1}^{D_h}
(
\mu_i^2
+
\sigma_i^2
-
\log(\sigma_i^2)
-
1
)
\]

Hint:

Loss must return a scalar.

---

## 4.3.3

Implement a VAE with:

\[
D_h = 2
\]

Train on MNIST.

Plot:

- Input image
- Reconstruction

for 10 random test samples.

Save corresponding indices.

Requirements:

- Linear activation for latent layers
- Output represents \(\log \sigma^2\)
- Use provided sampling layer

Hints:

- Normalize data
- If slow, train with first 10,000 training samples
- Consider `tf.keras.layers.Conv2DTranspose`
- Use stride = 2 for upsampling

---

## 4.3.4

Provide:

1. Scatter plot of latent space

   - 2D representation
   - color-coded by class

2. Sample systematically from latent space

Generate a pixel map of reconstructions.

Template code is available on TUWEL.

---

## 4.3.5

Select one random test image.

Generate:

- 100 reconstructions

Compute:

- pixel-wise variance across reconstructions

Create:

- heatmap of variance
- original image plot

Use brighter colors for larger variance.

---

## 4.3.6

Modify latent dimension:

\[
D_h = 32
\]

Retrain.

Again provide:

- input
- reconstruction

for the same 10 samples used in 4.3.3.

Compare results and interpret findings.

---

# Problem 4.4 (25%)

Binary classification of time series.

Each sequence:

\[
x \in \mathbb R^T
\]

with

\[
T = 120
\]

contains two short patterns far apart in time.

Class depends on relationship between these patterns.

---

## Mandatory Implementation Structure

Use:

- DataConfig
- Config
- DataModule class
- Networks (`flax.nnx.Module`)
- Model wrapper

### General Settings

- Optimizer: Adam
- Learning rate: \(3\times10^{-4}\)
- Batch size: 64
- Epochs: 20
- Random seed: 0

---

## 4.4.1

Download:

- `train_series.csv`
- `test_series.csv`

Each row:

- Time series
- Last column = class label

Tasks:

Plot several series from both classes and discuss:

- What patterns are visible?
- Where do patterns occur?
- What distinguishes the classes?
- What capabilities must a classifier possess to solve the task?

---

## 4.4.2

Implement baseline CNN:

```text
Conv1D(kernel_size=6, channels=32)
ReLU
Conv1D(kernel_size=6, channels=64)
ReLU
Global Average Pooling
Linear
```

Train model.

Provide:

- Learning curves
- Training accuracy
- Test accuracy

Ensure compatibility between:

- logits/output
- binary labels

Choose appropriate loss.

Questions:

- Why does this CNN struggle?
- Use `jnp.mean()` for pooling.
- Global standardization may help.

---

## 4.4.3

Implement scaled dot-product attention:

\[
Attention(Q,K,V)
=
softmax
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)
V
\]

Implement:

```python
dp_attn(q, k, v)
```

Support:

### Single-head

\[
Q,K,V
\in
\mathbb R^{B\times T\times D}
\]

### Multi-head

\[
Q,K,V
\in
\mathbb R^{B\times H\times T\times d_k}
\]

where:

- B = batch size
- T = sequence length
- H = number of heads
- \(d_k\) = per-head dimension

Output shape must equal input V shape.

Hints:

- Use last two axes for matrix multiplication.
- `jnp.swapaxes()` may help.
- Test with dummy arrays.

---

## 4.4.4

A `MultiHeadAttention` skeleton is provided.

Insert your scaled dot-product attention function into its `__call__()` method.

Implement network:

```text
Conv1D(kernel_size=6, channels=32)
ReLU
Conv1D(kernel_size=6, channels=64)
ReLU
Multi-Head Attention
Global Average Pooling
Linear
```

Convolutions extract local features.

Attention computes final representation.

Train using same settings as before.

Provide:

- Learning curves
- Training accuracy
- Test accuracy

Compare with CNN baseline and discuss differences.

Use:

```text
in_dim = 1
hidden_dim = 32
d_model = 64
kernel_size = 6
num_heads = 4
out_dim = 1
```

---