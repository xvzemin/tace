.. _environment-variables:

Environment variables
=====================

Set variables before starting a run. Values in ``misc.env`` override the
shell. Quote them as strings in
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`.

.. tab-set::

   .. tab-item:: YAML

      .. code-block:: yaml

         misc:
           env:
             TACE_EXECUTION: "eager"

   .. tab-item:: Linux / macOS

      .. code-block:: bash

         TACE_EXECUTION=eager tace-train -cn tace.yaml

   .. tab-item:: PowerShell

      .. code-block:: powershell

         $env:TACE_EXECUTION = "eager"
         tace-train -cn tace.yaml

Model execution
---------------

``TACE_EXECUTION`` controls the model, separately from individual operators.

.. container:: tace-choices

   Mode

   ``auto``
      Choose the :ref:`execution plan <execution-plans>` for the task (default).

   ``eager``
      Run without graph compilation or whole-model fusion.

   ``compile``
      Compile the graph with PyTorch.

   ``fused``
      Require a matching CUDA model and native EQX kernels.

Pass ``execution="eager"`` or another mode to ``load_tace``, ``TACEAseCalc``
or ``TACETorchSimCalc`` to override the setting for one model.

.. dropdown:: How modes affect export

   An explicit backend takes precedence. By default ``tace-export-eval``
   saves weights for ``auto`` and ``eager``, an AOTInductor package for ``compile``
   and a specialized package for ``fused``. Changing variables cannot rebuild
   an exported ``.pt2``. See :ref:`tace-export-tutorial` and :doc:`../deployment/lammps`.

Operator backends
-----------------

Use ``1`` to enable or ``0`` to disable a backend.
For explicitly enabled backends the first supported one in this table wins.

.. list-table::
   :header-rows: 1

   * - Variable
     - Default
     - Operators
   * - ``TACE_USE_EQX``
     - On
     - EquivariantX convolutions, contractions and linear maps
   * - ``TACE_USE_LUNA``
     - Off
     - :ref:`LunaEquivariance <install-luna>` FP32 CGTP with fused radial projection
   * - ``TACE_USE_OEQ``
     - Off
     - :ref:`OpenEquivariance <install-oeq>` convolutions
   * - ``TACE_USE_CUE``
     - Off
     - :ref:`cuEquivariance <install-cueq>` convolutions and symmetric contractions

Luna overrides the default EQX convolution when ``TACE_USE_EQX`` is unset.
For OEQ or CUEQ, turn off EQX and enable the chosen backend.

Precision and elements
----------------------

**TACE_USE_TF32** controls FP32 matrix multiplication only.
By default FP32 training without autocast uses TF32; inference and autocast
use IEEE. Set ``0`` for IEEE or ``1`` for TF32. Match any explicit ``dtype.matmul``
and do not enable TF32 with autocast.

**TACE_ALLOW_UNSUPPORTED_ELEMENTS** defaults to ``0``. Set ``1`` only for
evaluation to allow elements in the model but outside the selected head.
This does not provide missing reference energies or relax training checks.

Cache directories
-----------------

TACE stores downloaded models in ``~/.cache/tace/`` and compiled training
programs in ``~/.cache/tace/joint/``. EQX stores its CUDA runtime and kernels
in ``~/.cache/eqx/cuda/``.
