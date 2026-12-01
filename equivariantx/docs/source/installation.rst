.. _equivariantx-installation:

Installation
============

EQX and EquivariantX Foundation are included in the TACE distribution:

.. code-block:: bash

   git clone https://github.com/xvzemin/tace.git
   pip install ./tace

Requires Python >= 3.10, PyTorch >= 2.4, e3nn >= 0.4.4, and SciPy >= 1.15.
Fused CUDA operators require a compatible CUDA toolkit and C++ compiler.
Set ``CUDA_HOME`` if it is not detected.
Kernels compile on first use and are cached. PyTorch operators do not require
the CUDA build dependencies.

.. code-block:: python

   import equivariantx as eqx

With e3nn 0.4.x, import ``equivariantx`` before ``e3nn.o3``. Available O(3) degrees
are limited by that version's CG table. Local ``o2`` and ``co2`` accept time-reversal
labels directly. Global time-odd ``o3`` and ``co3`` irreps require:

.. code-block:: bash

   pip install --force-reinstall --no-deps \
     "e3nn @ git+https://github.com/xvzemin/e3nn.git@time-reversal"

See :ref:`equivariantx-api` for parameters and usage examples.

``backend=None`` uses ``equivariantx.ops.config.DEFAULT_BACKEND``, set once at
import to CUDA when available and optimized PyTorch otherwise.
``backend="torch"`` uses PyTorch on the input device, including GPUs. CUDA
implementations are loaded on demand. ``import equivariantx as eqx`` registers the operators
needed by compiled models without loading CUDA implementations or compiling kernels.
Import ``equivariantx`` before loading a compiled ``.pt2`` package containing EQX
operators.
