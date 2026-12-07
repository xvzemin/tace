# EquivariantX

EquivariantX (EQX) provides spherical and Cartesian equivariant operators
using PyTorch, with optional fused CUDA implementations.

## Installation

EQX and AtomFuse are included in the TACE distribution:

```bash
git clone https://github.com/xvzemin/tace.git
pip install ./tace
```

Requires Python >= 3.10, PyTorch >= 2.4, e3nn >= 0.4.4.
For fused kernels, provide a compatible CUDA toolkit and C++ compiler.
CUDA kernels compile on first use and are cached.

## First computation

Change a pair of vectors from channel-first to component-first order:

```python
import torch
import equivariantx as eqx

layout = eqx.o3.TransposeIrrepsLayout("2x1o", source="mul_ir", target="ir_mul")
x = torch.arange(6, dtype=torch.float32)
print(layout(x).tolist())  # [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
torch.testing.assert_close(layout.inverse(layout(x)), x)
```

The default backend selects CUDA when available and optimized PyTorch otherwise.
Use `backend="torch"` to select PyTorch explicitly, including on a GPU.
Operators support FP32 and FP64 and respect the TF32 matmul setting.
See [installation and runtime options](docs/source/installation.rst) for time-reversal
support and loading compiled models.

See the [runnable examples](examples/README.md) for tensor-product timings
and Tetris classification with independent interaction and product operators.

## API

| Module | API |
|---|---|
| `equivariantx.o3` | [Spherical O(3)](https://tace.readthedocs.io/en/latest/equivariantx/api/o3.html) |
| `equivariantx.co3` | [Cartesian O(3)](https://tace.readthedocs.io/en/latest/equivariantx/api/co3.html) |
| `equivariantx.co2` | [Cartesian O(2)](https://tace.readthedocs.io/en/latest/equivariantx/api/co2.html) |
| `equivariantx.o2` | [Spherical O(2)](https://tace.readthedocs.io/en/latest/equivariantx/api/o2.html) |
| Rotations, basis conversions, decomposition and module utilities | [Tools](https://tace.readthedocs.io/en/latest/equivariantx/api/tools.html) |

Each space provides convolutions, symmetric and asymmetric contractions, and
`TransposeIrrepsLayout`. See [convolution weights](https://tace.readthedocs.io/en/latest/equivariantx/api/convolutions.html)
and [shared neural network modules](https://tace.readthedocs.io/en/latest/equivariantx/api/nn.html).
Model adapters and specialized execution are in the bundled
[AtomFuse](../atomfuse/README.md) package.

## Tests

From the repository root:

```bash
pip install -e '.[dev]'
pytest equivariantx/tests
```

CUDA tests require a GPU and CUDA build dependencies. EQX tests do not require
TACE or AtomFuse.

## License

[Apache License 2.0](LICENSE.md).

## Citation

For a comprehensive citation of EquivariantX, please refer to our latest
manuscript unifying the four representations, listed below. It is not yet
published.

| Use | Reference |
|---|---|
| `o3`: spherical O(3) | [e3nn](https://github.com/e3nn/e3nn) |
| `co3`: Cartesian O(3) | We recommend citing [Cartesian TACE](#cartesian-tace) and [ICTP](https://github.com/nec-research/ictp). |
| `o2`: spherical O(2), including global/local conversion | [Local O(2)](#local-o2) |
| `co2`: Cartesian O(2) | [EquivariantX](#equivariantx-unpublished) |
| Any fused kernel | We recommend citing [EquivariantX](#equivariantx-unpublished) and [Sobek](https://github.com/Cortex-Discovery/sobek). |

### EquivariantX (unpublished)

Zemin Xu and Wenbo Xie. *EquivariantX: Unifying Spherical and Cartesian O(3)
and O(2) Representations with High-Performance Fused Kernels.*

### Cartesian TACE

```bibtex
@misc{xu2026spectralspatialtensoratomiccluster,
  title={Spectral/Spatial Tensor Atomic Cluster Expansion with Universal Embeddings in Cartesian Space},
  author={Zemin Xu and Wenbo Xie and P. Hu},
  year={2026},
  eprint={2509.14961},
  archivePrefix={arXiv},
  primaryClass={stat.ML},
  url={https://arxiv.org/abs/2509.14961},
}
```

### Local O(2)

```bibtex
@misc{xu2026lookingglassefficientparitycompletelearning,
  title={Through the Looking-Glass: Efficient Parity-Complete Learning via Local $O(2)$ Frames},
  author={Zemin Xu and Wenbo Xie},
  year={2026},
  eprint={2608.16592},
  archivePrefix={arXiv},
  primaryClass={physics.chem-ph},
  url={https://arxiv.org/abs/2608.16592},
}
```
