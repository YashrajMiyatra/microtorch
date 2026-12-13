# Building an N-Dimensional Tensor Autograd Engine from Scratch

This walkthrough explains the core engineering design behind **MicroTorch**: how to go from plain Python lists to a reverse-mode automatic differentiation engine, batched neural network layers, transformer normalization/attention, and modern optimizers—with **zero external dependencies**.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Nested Python Lists"] --> B["Flat 1D Float Buffer (_flat) + shape"]
    B --> C["Forward Ops (+, *, @, ReLU, Softmax)"]
    C --> D["Dynamic Computation DAG (_prev, _backward)"]
    D --> E["Topological Sort + Reverse-Mode Adjoints"]
    E --> F["Optimizers (SGD, AdamW, RMSprop) + Schedulers (OneCycleLR)"]
```

---

## Step 1: Tensor Storage (`microtorch/tensor.py`)

Instead of mutating deeply nested Python lists during math operations, `Tensor` stores:
- **`self.shape`**: a tuple of dimensions, e.g. `(4, 8)` or `()` for scalars.
- **`self._flat`**: a contiguous 1D Python `list[float]` computed by `_flatten(data)`.
- **`self.data`**: a lazy property calling `_unflatten(self._flat, self.shape)` only when human-readable nested lists are needed.

Why a flat buffer?
- Elementwise ops (`+`, `-`, `*`, `/`), reductions (`sum`, `mean`), and matrix multiplication (`@`) iterate over contiguous offsets without recursive list allocations.
- Accumulating gradients (`self.grad._flat[i] += ...`) becomes an $O(1)$ indexed update.

---

## Step 2: Reverse-Mode Autograd & Dynamic DAG

Every operation creates a new `Tensor` recording:
1. **`_children` (`_prev`)**: the set of input tensors that produced this output.
2. **`_op`**: a label (`"+"`, `"@"`, `"ReLU"`, `"RMSNorm"`) used by `microtorch/viz.py` to render ASCII trees and Mermaid graphs.
3. **`_backward`**: a closure capturing the inputs and output, applying the **chain rule** to accumulate local gradients into each child's `.grad`.

When `loss.backward()` runs:
1. A depth-first topological sort builds `topo` ordered from inputs to `loss`.
2. `loss.grad` is seeded with `1.0`.
3. Iterating `reversed(topo)` invokes each node's `_backward()` once, safely handling fan-out (nodes used multiple times) via `+=` gradient accumulation.

---

## Step 3: Broadcasting & Matrix Multiplication Adjoints

In 2D matrix multiplication $C = A @ B$ where $A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$:
- $\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C} @ B^T$
- $\frac{\partial L}{\partial B} = A^T @ \frac{\partial L}{\partial C}$

When elementwise operations broadcast shapes like `(Batch, Features) + (1, Features)` (e.g., adding a bias vector in `Linear`), backward gradients along the broadcasted axis are summed back down to `(1, Features)` so shapes match during parameter updates.

---

## Step 4: Neural Network Modules (`microtorch/nn.py`)

`Module` inspects `self.__dict__` (including nested `Module`s and lists like `Sequential.layers`) to automate:
- `parameters()`: collects all `Parameter` tensors for optimizers.
- `zero_grad()`: clears `.grad` before each step.
- `train()` / `eval()`: toggles `self.training` recursively (used by inverted `Dropout`).
- `state_dict()` / `load_state_dict()`: saves and restores parameter weights.

Key implemented building blocks:
- **Linear & Activations**: `Linear`, `Sequential`, `ReLU`, `Sigmoid`, `Tanh`, `Softmax`
- **Normalization & Attention**: `LayerNorm`, `RMSNorm`, `MultiHeadAttention` (`Softmax(QK^T / sqrt(d_k)) V`)
- **Loss Functions**: `MSELoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss`, `L1Loss`, `SmoothL1Loss`, `CosineSimilarity`, `CosineEmbeddingLoss`, `TripletMarginLoss`, `LabelSmoothingCrossEntropyLoss`

---

## Step 5: Optimizers, Grad Scaling & LR Schedules (`microtorch/optim.py`, `microtorch/lr_scheduler.py`)

Training deep models reliably requires more than vanilla SGD:
- **Optimizers**: `SGD` (with momentum), `Adam`, `AdamW` (decoupled weight decay), `Adagrad`, and `RMSprop` (with optional centered variance & momentum).
- **Stability Utilities**: `clip_grad_norm_`, `clip_grad_value_`, `GradientAccumulator`, and `GradScaler` (dynamic overflow detection and loss-scale backoff).
- **Learning Rate Policies**: `StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `CosineAnnealingWarmupLR`, and `OneCycleLR`.

---

## Try It Yourself

Run the interactive XOR training + graph visualizer demo:

```bash
python3 examples/train_classifier.py
```

Or run the autograd benchmark & full test suite:

```bash
python3 benchmarks/bench_autograd.py
python3 -m unittest discover -s tests -v
```
