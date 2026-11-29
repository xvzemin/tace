.. _acceleration-tutorial:

Acceleration
============

The standard NVIDIA GPU workflow combines EQX operators with AOTI for both training
and inference. Set environment variables before constructing, loading, or exporting 
the model. The complete variable reference, defaults, and setting examples are in
:doc:`environment_variables`.

Standard workflow
-----------------

.. figure:: ../_static/acceleration.svg
   :width: 100%

Training
~~~~~~~~

TACE provides two training modes that are designed to produce equivalent
training results. We currently recommend the first mode, as the second
is still under active development.

Training with EQX and Compilation (Recommended)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This mode enables optimized EQX operators and model compilation.
It is applicable to all supported model architectures and training
configurations. Users can flexibly combine these acceleration options
by setting the corresponding environment variables.

To train with both EQX operators and model compilation enabled:

.. code-block:: bash

   TACE_USE_EQX=1 TACE_USE_COMPILE=1 tace-train -cn tace.yaml


Model-Specific Fast Training (Experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This mode provides model-specific optimizations for selected
architectures. Beyond individual operator optimizations, it enables
more extensive fusion across the model, potentially achieving higher
training throughput.

To launch model-specific fast training:

.. code-block:: bash

   tace-fast-train -cn tace.yaml

.. note::

   Model-specific fast training is still under active development
   and is not supported by all model architectures. We currently
   recommend using the first training mode for general-purpose training.


Inference
~~~~~~~~~

Export the trained checkpoint with EQX operators and load the compiled package
for evaluation or simulation:

.. code-block:: bash

   TACE_USE_EQX=1 tace-export-eval \
     -m model.ckpt --backend aoti --device cuda

.. code-block:: python

   from tace.interface.ase import TACEAseCalc

   calc = TACEAseCalc(model="model.pt2", device="cuda")

``tace-export-eval`` produces the package for ASE/TorchSim. For LAMMPS, use
``tace-export-lammps`` with the same ``--backend aoti --device cuda`` options;
see :ref:`tace-export-tutorial` for loading instructions.

The AOTI export commands enable the compilation path automatically.
Exporting with ``state_dict`` or ``full_model`` does **not** compile the model.

Alternative backends
--------------------

EQX is enabled by default. Set ``TACE_USE_EQX=0`` before selecting another
backend below. Keep ``TACE_USE_COMPILE=1`` for compiled training 
and ``--backend aoti`` for compiled inference.

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Priority
     - Environment variable
     - Scope
   * - 1. EquivariantX
     - ``TACE_USE_EQX=1``
     - Convolution, ACE, element-dependent Linear, and gates
   * - 2. LunaEquivariance
     - ``TACE_USE_LUNA=1``
     - CGTP convolution
   * - 3. OpenEquivariance
     - ``TACE_USE_OEQ=1``
     - CGTP convolution
   * - 4. cuEquivariance
     - ``TACE_USE_CUE=1``
     - CGTP convolution and symmetric contraction

If several flags are enabled, each operator selects the highest-priority
backend it supports: **EQX > Luna > OEQ > CUEQ**. 

For example, replace EQX with OEQ while keeping the same workflow:

.. code-block:: bash

   TACE_USE_EQX=0 TACE_USE_OEQ=1 TACE_USE_COMPILE=1 tace-train -cn tace.yaml

   TACE_USE_EQX=0 TACE_USE_OEQ=1 tace-export-eval \
     -m model.ckpt --backend aoti --device cuda

For the standard EQX workflow, the equivalent Python setup is:

.. code-block:: python

   from tace.utils.env import enable_acceleration

   enable_acceleration(enable_eqx=True, enable_compile=True)

This preserves existing settings. ``force=True`` also disables unselected
backends. ASE, TorchSim and ``TACEWrapper.from_checkpoint`` for NValCHEMI
accept ``enable_luna=True`` alongside the other backend options. For example:

.. code-block:: python

   from tace.interface.ase import TACEAseCalc

   calc = TACEAseCalc("TACE-OAM-L", device="cuda", enable_eqx=False, enable_luna=True)

.. _eqx-streaming:

EQX in TACE
-----------

|eqx-convolutions|

.. list-table:: Model-to-operator mapping
   :header-rows: 1
   :widths: 34 66

   * - TACE operation
     - EQX implementation
   * - ``cgtp``
     - ``equivariantx.o3.O3TensorProductConv``
   * - ``o2_cgtp``
     - ``equivariantx.o2.O2O3TensorProductConv``
   * - ``co3``
     - ``equivariantx.co3.CartesianTensorProductConv``
   * - ``uu_o2``
     - ``equivariantx.o2.UuO2TensorProductConv``
   * - ``w6j_mag``
     - ``equivariantx.o3.Wigner6jTensorProductConv``
   * - ``uv_o2`` / ``uv_o2_mag``
     - ``equivariantx.o2.UvO2TensorProductConv``
   * - TECE-OAM-RRA ``so2``
     - ``equivariantx_foundation.models.tace.tece_oam_rra``
   * - Standard ACE
     - ``equivariantx.o3.UuuFullyConnectedSymmetricContraction``
   * - Gated bilinear ACE (Foundation)
     - ``equivariantx_foundation.models.tace.bilinear.BilinearContraction``
   * - Nonlinear CGTP / ICTD ACE
     - ``equivariantx_foundation.models.tace.nonlinear_ace``


Precision and warmup
--------------------

Training precision is configured through ``dtype.model``, ``dtype.autocast``,
and ``dtype.matmul``; see :doc:`training`. With ``dtype.matmul: null``,
``TACE_MATMUL_PRECISION=ieee|tf32`` or ``TACE_USE_TF32=0|1`` selects the FP32
matrix multiplication mode. Conflicting explicit settings are rejected.

.. list-table:: Default TF32 for FP32 operations
   :header-rows: 1
   :widths: 40 30 30

   * - ``TACE_USE_TF32``
     - Training
     - Inference
   * - Unset
     - Enabled
     - Disabled
   * - ``1``
     - Enabled
     - Enabled
   * - ``0``
     - Disabled
     - Disabled

Choose precision before compilation or export; changing the environment does
not recompile an AOTI package. Geometry, labels, and physical output reductions
remain float64 independently of the network precision.

.. _tace-export-tutorial:

Export and deployment
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Command
     - Backend
     - Purpose
   * - ``tace-export-train``
     - State dictionary
     - Continued training or fine-tuning
   * - ``tace-export-eval``
     - ``state_dict`` / ``full_model``
     - Native PyTorch inference
   * - ``tace-export-eval``
     - ``aoti``
     - Compiled graph for ASE and TorchSim
   * - ``tace-export-lammps``
     - ``mliap`` / ``aoti``
     - Eager or compiled LAMMPS ML-IAP model

.. important::

   AOTI export requires PyTorch >= 2.13. If using OEQ, use OEQ >= 0.6.4.
   Supported outputs include energy, forces, stress, virials, charges, and
   noncollinear magnetic forces. For TACE-LES, this CLI exports frozen graph
   inference with the periodic, field-free charge solver. For the separate
   single-rank CUDA joint training package see :doc:`les`.

ASE and TorchSim
~~~~~~~~~~~~~~~~

The standard export command above writes ``model.pt2``. TACE creates
synthetic inputs with dynamic node, edge, and graph dimensions; ``--sample``
is an optional override, not a requirement.

``load_tace("model.pt2", device="cuda")`` also loads the compiled graph directly.
The package does not call ``torch.compile`` again, but external operator
registrations and their runtime dependencies remain necessary. EQX-generated
kernels may still require first-use compilation if their cache is absent.
Validate the exported model in the deployment environment.

For non-compiled inference:

.. code-block:: bash

   tace-export-eval -m model.ckpt --backend state_dict --device cpu

This writes ``model.ckpt-state_dict.pt``. The ``full_model`` backend instead
writes ``model.ckpt-full_model.pt`` and is more dependent on Python package
versions.

LAMMPS
~~~~~~

Export a package and an ML-IAP loader:

.. code-block:: bash

   TACE_USE_EQX=1 tace-export-lammps \
     -m model.ckpt --backend aoti --device cuda

This writes:

.. code-block:: text

   model.ckpt-lammps_aoti.pt2   compiled package
   model.ckpt-lammps_aoti.pt    ML-IAP loader containing the package

Point LAMMPS to the loader, not the raw package:

.. code-block:: text

   pair_style mliap unified model.ckpt-lammps_aoti.pt 0
   pair_coeff * * H C N

Use ``--aoti-package`` to choose the package path. ML-IAP requires CUDA Kokkos;
multi-rank runs also require CUDA-aware MPI. See :doc:`lammps` for setup.

Compile for a compatible deployment OS, PyTorch/CUDA ABI, and GPU architecture.
A CUDA package cannot be loaded on CPU. Set backend flags before exporting a
full model or AOTI graph; they do not replace operators in an already compiled
artifact.

Specialized TACE-OAM-L execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   tace-export-lammps -m TACE-OAM-L.pt --device cuda --backend eqx-foundation \
     -o oam-l-mliap.pt

Use ``oam-l-mliap.pt`` with ``pair_style mliap/kk unified`` as above.
The capacity loader selects a compiled force graph or receiver tiles
using the pair count and available device memory. If the whole-system
node states no longer fit, it can recompute them or split the atomic
energies into domains. The throughput-only loader uses
``--backend eqx-foundation-throughput``. Both use LAMMPS periodic image
vectors and require **one MPI rank**. See :doc:`lammps` for deployment.

For direct PyTorch use, convert the canonical loaded adapter:

.. code-block:: python

   from equivariantx_foundation.models.tace.tace_oam_l import optimize_oam_l
   from tace.lightning import load_tace

   ref = load_tace("TACE-OAM-L.pt", device="cuda", dtype="float32")
   ref.eval().requires_grad_(False)
   model = optimize_oam_l(ref, memory_mode="stream", fused_geometry=True)

The wrapper is independent but its parameter objects are **shared** with
``ref``; optimizer updates through either model change both. The canonical
state-dict keys and requested properties do not change. For training,
leave the parameters trainable, call ``train()``, and use the same optimizer
and property-loss code as for the source model.

For single-stream E/F/S training with FP32 model parameters and fused AdamW,
unchanged minibatches with the same number of structures can share CUDA
Graph workspaces. Set maximum real atom and directed-edge counts per bucket:

.. code-block:: python

   from equivariantx_foundation.models.tace.training import MultiBucketEFSTrainingStep

   step = MultiBucketEFSTrainingStep(
       model, optimizer, capacities, share_workspace=True, native_product=True
   )
   predictions = step(batch)

For any of the released L, 7M and TECE-RRA models (OAM or OMat24), use
the architecture-specific differentiable model before creating the optimizer:

.. code-block:: python

   from equivariantx_foundation import optimize
   from tace.lightning import load_tace

   ref = load_tace("TACE-OAM-7M.pt", device="cuda", dtype="float32",
                   target_property=["energy", "forces", "stress"])
   model = optimize(ref, family="tace").train()
   optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
   step = MultiBucketEFSTrainingStep(model, optimizer, capacities, share_workspace=True)
   step.prepare_all(example_batches)

For 7M and TECE keep ``native_product=False`` (the default). If memory is
limited, TECE can also use the original model with the same replay step.
For the released TECE FP32 layout, the optimized training model evaluates
the local edge expansion, its input gradients, and the mixed second derivative
needed by force and stress losses in CUDA. Higher-order differentiation uses
the same products in PyTorch. FP64 retains the ordinary expansion.
``prepare_all`` warms the supplied shapes before capturing their graphs;
it does not advance the optimizer. Other buckets are captured on first use.

For the L architecture, each step computes the first scalar lift on the species table, gathers
edge endpoint types once, and reduces the final invariant quadratic
contraction to the squared norms of the six angular irreps. The frozen
coefficient adjoint applies transposed per-species matrices without saving
primal quadratic features. Two inference schedules are available:

* ``memory_mode="stream"`` retains the narrow edge state for the force
  derivative and projects the 2,688 late-layer path weights in tiles.
  ``fused_projection=True`` keeps the bias explicit for a 128-channel GPU
  matrix product without padded activation lanes.
* ``memory_mode="recompute"`` trades compute for capacity: derive the two
  edge heads again from the shared 64-channel embedding and tile both the
  quadratic contraction and its wide coefficient adjoint by atom.

``fused_geometry=True`` fuses all six angular degrees with the physical
cutoff, retaining the direction normalization and geometry precision.
``grouped_coefficients=True`` optionally groups frozen FP32 coefficient
maps by species without packing the wide feature tensors. Its native
kernel selects the original implementation for small maps; selection uses
actual dimensions at runtime, not the example used for export. Neither
option selects a new precision policy. Timing depends on the graph, model
dtype, and hardware; measure complete MD steps or optimizer updates.
