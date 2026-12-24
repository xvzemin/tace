.. _environment-variables:

Environment variables
=====================

Set ``TACE_*`` variables before starting Python or ``tace-train``.
``TACE_EXECUTION`` selects a model execution mode. The other switches use
``1`` for on and ``0`` for off.

Setting variables
-----------------

To run the original model with the selected operators on Linux or macOS:

.. code-block:: bash

   TACE_EXECUTION=eager tace-train -cn tace.yaml

In PowerShell, set variables before launching the command:

.. code-block:: powershell

   $env:TACE_EXECUTION = "eager"
   tace-train -cn tace.yaml

In a training YAML, ``misc.env`` overrides shell values with the same names
before model construction. Quote the values as strings:

.. code-block:: yaml

   misc:
     env:
       TACE_EXECUTION: "eager"

Model execution
---------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - TACE_EXECUTION
     - Behavior
   * - ``auto`` (default)
     - Select a training plan from the device, model, outputs, loss and strategy.
       Run ordinary inference from weights eagerly. See :doc:`acceleration`.
   * - ``eager``
     - Run the model with the selected operators, without graph compilation or
       model-level fusion. EQX may still build individual CUDA kernels.
   * - ``compile``
     - Use PyTorch graph compilation without selecting a specialized model.
       Compiled training still produces ordinary checkpoints.
   * - ``fused``
     - Require a matching whole-model CUDA program and native EQX kernels.
       Unsupported devices, tasks and architectures raise an error.

Pass ``execution="eager"``, ``"compile"``, ``"fused"`` or ``"auto"`` to
``load_tace``, ``TACEAseCalc`` or ``TACETorchSimCalc`` to override the
environment for one model. Omitting the argument uses the environment.

Operator backends
-----------------

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - Variable
     - Unset
     - Effect of ``1``
   * - ``TACE_USE_EQX``
     - Enabled (native CUDA when available, PyTorch otherwise); ``0`` disables EQX
     - Use EquivariantX for supported convolutions, ACE contractions,
       element-dependent Linear maps, and Cartesian operators.
   * - ``TACE_USE_LUNA``
     - Not enabled
     - Fuse the last radial Linear into FP32 spherical CGTP convolutions
       with :ref:`LunaEquivariance 0.4.0+ <install-luna>`. This overrides the
       default EQX convolution when ``TACE_USE_EQX`` is unset.
   * - ``TACE_USE_OEQ``
     - Not enabled
     - Use OpenEquivariance for supported tensor-product convolutions.
   * - ``TACE_USE_CUE``
     - Not enabled
     - Use cuEquivariance for supported convolutions and MACE symmetric
       contractions.

When multiple backends are explicitly enabled, each operator selects the
first supported one in **EQX > LunaEquivariance > OEQ > CUEQ** order.
To use OEQ or CUEQ instead of the default EQX, set ``TACE_USE_EQX=0`` and
enable the chosen backend. See :ref:`installation` for required packages.

Export
------

An explicit export format takes precedence over ``TACE_EXECUTION``.
``tace-export-eval`` saves weights in ``auto`` and ``eager``, an AOTInductor
package in ``compile`` and a specialized package in ``fused``.
Python, ASE, TorchSim and :doc:`nvalchemi` load the same
:ref:`exported inference package <tace-export-tutorial>`. Changing variables
when loading a ``.pt2`` package does not rebuild its graph. For NVIDIA ALCHEMI
Toolkit, use ``auto`` or ``eager`` with weights and export a ``.pt2`` for
compiled inference. For MPI, use ``tace-export-lammps --backend aoti``.
See :doc:`lammps`.

.. _tace-memory-first:

Radial MLP fusion
-----------------

``TACE_MEMORY_FIRST`` selects the radial MLP fusion boundary for EQX-backed
spherical and Cartesian O(3) CGTP, O(2)-CGTP, UU-O(2), and TECE convolutions.

``uv_o2`` and ``uv_o2_mag`` always stream the complete radial MLP when EQX is
enabled, independently of this option. Edge embedding remains unchanged.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Value
     - Behavior
   * - ``1``
     - Fuse the complete radial MLP into bounded edge tiles and recompute its
       hidden activations during backward, reducing retained radial activations.
   * - Unset or ``0`` (default)
     - Evaluate hidden layers with PyTorch and fuse only the final projection
       into the convolution.

In the joint CGTP training program, ``1`` tiles wide final radial projections
with the convolution and its derivatives. Earlier hidden layers stay outside
the tiles. The default schedule allows materializing the projection.

Set this option before model construction or compilation. It applies to
training and evaluation without changing model parameters or checkpoint
layout. Measure peak memory and complete training steps for the chosen model:
full fusion can trade throughput for lower activation memory, while the total
memory cost also depends on the convolution and derivative workload.

.. code-block:: bash

   # Default: fuse only the final radial projection.
   TACE_EXECUTION=compile tace-train -cn tace.yaml

   # Stream the complete radial MLP to reduce memory.
   TACE_EXECUTION=compile TACE_MEMORY_FIRST=1 tace-train -cn tace.yaml

FP32 matrix multiplication
--------------------------

``TACE_USE_TF32=1`` enables TF32 for supported FP32 matrix multiplications.
Use ``0`` for IEEE arithmetic. Neither setting changes the parameter dtype or
geometry precision.

When the switch is unset and ``dtype.matmul`` is ``null``, FP32 training without
autocast selects TF32; inference and autocast select IEEE. An explicit
``dtype.matmul`` must agree with ``TACE_USE_TF32``. Autocast and explicit TF32
cannot be enabled together.

.. code-block:: bash

   TACE_USE_TF32=0 tace-train -cn tace.yaml

Element support
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 12 60

   * - Variable
     - Default
     - Effect of ``1``
   * - ``TACE_ALLOW_UNSUPPORTED_ELEMENTS``
     - ``0``
     - In evaluation mode, allow a head to use elements outside its own
       ``atomic_numbers`` list but inside the model's element table.
       This does not supply missing atomic energies or relax training checks.

Cache directories
-----------------

TACE stores downloaded models in ``~/.cache/tace/`` and compiled training
programs in ``~/.cache/tace/joint/``. EQX stores its CUDA runtime and kernels
in ``~/.cache/eqx/cuda/``.
