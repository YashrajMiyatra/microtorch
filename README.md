<div align="center">

# 🔥 MicroTorch

### A Lightweight, Zero-Dependency Tensor Autograd Engine & Neural Network Framework from Scratch

[![CI](https://github.com/YashrajMiyatra/microtorch/actions/workflows/ci.yml/badge.svg)](https://github.com/YashrajMiyatra/microtorch/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Dependencies](https://img.shields.io/badge/dependencies-zero-success.svg)](https://github.com)
[![Tests](https://img.shields.io/badge/tests-89%20passing-3fb950.svg)](tests/)

*Build N-dimensional reverse-mode automatic differentiation, transformer primitives, and training optimizers from first principles in pure Python.*

📖 **[Read the Step-by-Step Guide: How to Build MicroTorch from Scratch →](GUIDE.md)**

</div>

---

## 💡 Why MicroTorch?

Most from-scratch tutorials implement scalar-only autograd (like `micrograd`), which cannot perform batched matrix operations cleanly or mirror real PyTorch modules.

**MicroTorch** implements **full N-dimensional Tensors with reverse-mode automatic differentiation**, broadcasting, transformer layers (`MultiHeadAttention`, `LayerNorm`, `RMSNorm`), 9 loss functions, 8 optimizers, LR schedulers, and DAG visualizers with **zero external dependencies** (no NumPy, no PyTorch).

```mermaid
flowchart LR
    Input["Tensor(shape, _flat)"] --> Ops["MatMul / Broadcasting / Activations"]
    Ops --> Graph["Dynamic Computation Graph"]
    Graph --> Backward["Topological Reverse-Mode Backward"]
    Backward --> Step["AdamW / RMSprop + OneCycleLR"]
```

---

## 🌟 Implemented Modules

| Category | Components |
| :--- | :--- |
| **Autograd Core** | `Tensor`, dynamic DAG, broadcasting, reductions (`sum`, `mean`), `@` matmul, `T` transpose |
| **Layers & Norms** | `Module`, `Parameter`, `Linear`, `Sequential`, `MultiHeadAttention`, `LayerNorm`, `RMSNorm`, `Dropout` |
| **Activations** | `ReLU`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `LeakyReLU`, `ELU`, `Softplus`, `Mish`, `Softmax` |
| **Loss Functions** | `MSELoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss`, `L1Loss`, `SmoothL1Loss`, `CosineSimilarity`, `CosineEmbeddingLoss`, `TripletMarginLoss`, `LabelSmoothingCrossEntropyLoss` |
| **Optimizers** | `SGD` (momentum), `Adam`, `AdamW`, `Adagrad`, `RMSprop`, `NAdam`, `Adamax`, `RAdam` |
| **Training Utilities** | `GradientAccumulator`, `GradScaler`, `clip_grad_norm_`, `clip_grad_value_`, `compute_gradient_penalty` |
| **LR Schedulers** | `StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `CosineAnnealingWarmupLR`, `OneCycleLR`, `ReduceLROnPlateau` |
| **Visualization** | `to_ascii_tree()`, `to_mermaid()` computation DAG exporters |

---

## 📦 Installation

```bash
pip install git+https://github.com/YashrajMiyatra/microtorch.git
```

Or clone and run directly with zero dependencies:

```bash
git clone https://github.com/YashrajMiyatra/microtorch.git
cd microtorch
python3 examples/train_classifier.py
```

---

## 🚀 Quickstart

### 1. Minimal Autograd Example
```python
from microtorch import Tensor

x = Tensor(2.0, requires_grad=True)
y = Tensor(3.0, requires_grad=True)

z = (x * y + 3.0) ** 2.0
z.backward()

print(f"z value : {z.item()}")      # 81.0
print(f"dz / dx : {x.grad.item()}") # 54.0
print(f"dz / dy : {y.grad.item()}") # 36.0
```

### 2. Training a Neural Network (XOR)
```python
from microtorch import Tensor, Sequential, Linear, ReLU, MSELoss, Adam

X = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = Tensor([[0.0], [1.0], [1.0], [0.0]])

model = Sequential(
    Linear(2, 8),
    ReLU(),
    Linear(8, 1),
)

criterion = MSELoss()
optimizer = Adam(model.parameters(), lr=0.05)

for epoch in range(150):
    loss = criterion(model(X), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(f"Final Loss: {loss.item():.6f}")
```

### 3. Transformer Block (`RMSNorm` + `MultiHeadAttention`)
```python
from microtorch import Tensor, RMSNorm, MultiHeadAttention

x = Tensor.randn(4, 16, requires_grad=True)
norm = RMSNorm(16)
attn = MultiHeadAttention(d_model=16, n_heads=4)

out = attn(norm(x)).sum()
out.backward()
```

---

## 📊 Verified Benchmarks (Pure Python, Zero C/NumPy Extensions)

Measured locally using `python3` (`benchmarks/bench_autograd.py` and `examples/train_classifier.py`):

| Benchmark | Workload | Measured Time |
| :--- | :--- | :--- |
| **Deep Graph Autograd** | 200 sequential ops (`loss.backward()`, 50 runs) | **0.556 ms avg** (`0.347 ms` min) |
| **Batched Matrix Multiply** | `16x32 @ 32x16` forward + backward | **2.942 ms avg** |
| **XOR MLP Training** | `2 -> 8 -> 1` ReLU network, 150 epochs w/ Adam | **34.42 ms total** (`0.000001` loss) |
| **Transformer Self-Attention** | `RMSNorm` + `MultiHeadAttention` (`seq=4, d=16`) | **2.278 ms avg** |

---

## 📊 Computation Graph Visualizer

```python
from microtorch import to_ascii_tree
print(to_ascii_tree(loss))
```

```text
└── Tensor(shape=() [op: *])
    ├── Tensor(shape=() [op: sum])
    │   └── Tensor(shape=(4, 1) [op: *])
    │       └── Tensor(shape=(4, 1) [op: +])
    │           ├── Tensor(shape=(4, 1) [op: *])
    │           │   ├── Tensor(shape=(4, 1))
    │           │   └── Tensor(shape=())
    │           └── Tensor(shape=(4, 1) [op: +])
    │               ├── Tensor(shape=(4, 1) [op: @])
    ...
```

---

## 🧪 Testing

```bash
python3 -m unittest discover -s tests -v
```

All **89 unit tests** pass across Python 3.10, 3.11, 3.12, and 3.13 in CI.

---

## 📜 License

MIT License. See [LICENSE](LICENSE) for details.
