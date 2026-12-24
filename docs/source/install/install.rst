.. _installation:

Installation
============

Install :ref:`TACE <install-core>` with the PyTorch build for your device.
For optional components, see :ref:`acceleration backends <install-accelerators>`,
:ref:`simulation engines <install-engines>` and
:ref:`optional dependencies <install-extras>`.

.. _install-requirements:

System and device requirements
------------------------------

**Operating systems:** TACE is designed to run on Linux, macOS and Windows.
Only Linux is supported for the full feature set. On macOS and Windows, only
basic PyTorch model inference is guaranteed. Some acceleration backends may
work, but the full range of acceleration options is generally unavailable.

**Devices:** TACE selects CUDA when available and CPU otherwise. On macOS,
use CPU for double-precision geometry. Apple MPS does not support FP64.
Native CUDA kernels require an NVIDIA GPU.

**Software:** TACE v0.2.5 requires Python 3.10 or newer and PyTorch
``>=2.4``. Use PyTorch ``>=2.13`` for
:ref:`AOTInductor inference packages <tace-export-tutorial>`.

.. _install-core:

Core installation
-----------------

.. _choose-python-and-pytorch:

.. dropdown:: Create a Python environment (optional)

   To start in a clean environment, use
   `micromamba <https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html>`__:

   .. code-block:: bash

      micromamba create -n tace -c conda-forge python=3.12 pip -y
      micromamba activate tace

.. _install-verify:

Install and verify TACE
^^^^^^^^^^^^^^^^^^^^^^^

Install the `PyPI release <https://pypi.org/project/tace/>`__ for eager
inference with a released model. Pip installs PyTorch as a dependency if needed:

.. code-block:: bash

   pip install tace

For the current models, bundled libraries and tutorial files, install from source instead:

.. code-block:: bash

   git clone https://github.com/xvzemin/tace.git
   cd tace
   pip install .

To try the installation, :doc:`predict silicon energy and forces </guide/ase>`
or :ref:`train on the bundled BaTiO₃ dataset <first-fit>`.
Run the ``pip install ".[extra]"`` commands below **from the checkout root**.
For a PyPI installation use ``tace[extra]`` only if that release provides
the extra. For example, `v0.2.4 <https://pypi.org/project/TACE/0.2.4/>`__
does not include the ``spb`` extra.

.. _optional-components:
.. _install-accelerators:

Acceleration backends
---------------------

EQX is the default. To try an alternative, choose one backend and set its
switches before starting TACE. The training commands below use a POSIX shell;
run them from the directory containing ``tace.yaml``. For PowerShell or YAML
syntax see :doc:`/guide/environment_variables`.

.. _install-eqx:

EquivariantX (EQX)
^^^^^^^^^^^^^^^^^^

:doc:`EquivariantX </equivariantx>` accelerates TACE convolutions, many-body
products and linear maps. It is **included in the checkout**: no extra or
environment switch is needed. EQX selects native NVIDIA kernels when a
compatible CUDA toolkit, C++ compiler and Ninja are available. Otherwise
it uses PyTorch on the selected device. CPU execution needs no CUDA toolkit.

TACE also includes :ref:`automatic execution planning <execution-plans>`.
No separate runtime package is required.

.. _install-oeq:

OpenEquivariance (OEQ)
^^^^^^^^^^^^^^^^^^^^^^

`OpenEquivariance <https://github.com/PASSIONLab/OpenEquivariance>`__ accelerates
supported tensor-product convolutions. The extra installs ``openequivariance>=0.6.4``.

.. code-block:: bash

   pip install ".[oeq]"

Enable for a run: ``TACE_USE_EQX=0 TACE_USE_OEQ=1 tace-train -cn tace.yaml``.

.. _install-cueq:

CuEquivariance (CuEq)
^^^^^^^^^^^^^^^^^^^^^

`CuEquivariance <https://github.com/NVIDIA/cuEquivariance>`__ provides NVIDIA
kernels for supported convolutions and MACE-style symmetric contractions.
Choose the tab matching your PyTorch CUDA build.

.. tab-set::

   .. tab-item:: CUDA 12
      :sync: cuda12

      .. code-block:: bash

         pip install ".[cueq12]"

   .. tab-item:: CUDA 13
      :sync: cuda13

      .. code-block:: bash

         pip install ".[cueq13]"

Enable for a run: ``TACE_USE_EQX=0 TACE_USE_CUE=1 tace-train -cn tace.yaml``.

.. _install-luna:

LunaEquivariance
^^^^^^^^^^^^^^^^

`LunaEquivariance <https://github.com/HPC-AI-Team/LunaEquivariance>`__ 0.4.0 or
newer fuses the last radial Linear into spherical CGTP convolutions. Use Linux,
PyTorch 2.8 or newer, an NVIDIA GPU with compute capability 8.0+ and a CUDA
toolkit matching PyTorch's CUDA major version.

.. code-block:: bash

   pip install ".[luna]"

Enable for a run: ``TACE_USE_LUNA=1 tace-train -cn tace.yaml``.
Use FP32 with a single radial MLP. Degree-dependent radial networks and
``element`` or ``element2`` edge embeddings are not supported.

.. _install-engines:

Inference and simulation engines
--------------------------------

.. _install-ase:

ASE
^^^

`ASE <https://docs.ase-lib.org/>`__ is included in the base installation. Use
``TACEAseCalc`` to calculate energy and forces, relax a structure or run
dynamics. Start with the :doc:`first prediction </guide/ase>`.

.. _install-torchsim:

TorchSim
^^^^^^^^

`TorchSim <https://torchsim.github.io/torch-sim/>`__ runs batched atomistic
simulations. Use Python 3.12 or later for TorchSim 0.7:

.. code-block:: bash

   pip install ".[torchsim]"

Use :doc:`TACETorchSimCalc </guide/torchSim>` to evaluate a batch of structures.

.. _install-mliap:

LAMMPS ML-IAP
^^^^^^^^^^^^^

`LAMMPS ML-IAP <https://docs.lammps.org/pair_mliap.html>`__ runs a TACE
potential inside LAMMPS. Install the Python-side dependencies (CuPy and Cython)
for the CUDA major version of your PyTorch build:

.. tab-set::

   .. tab-item:: CUDA 12
      :sync: cuda12

      .. code-block:: bash

         pip install ".[lammps12]"

   .. tab-item:: CUDA 13
      :sync: cuda13

      .. code-block:: bash

         pip install ".[lammps13]"

These extras do **not** install the LAMMPS executable. Follow the
:ref:`LAMMPS build instructions <build-lammps>` or, if you already have a
CUDA Kokkos build with ML-IAP, :ref:`check it with run 0 <lammps-check>`.

.. _install-openmm:

OpenMM
^^^^^^

`OpenMM-ML <https://github.com/openmm/openmm-ml>`__ makes a TACE ASE calculator
available as a potential in an OpenMM system:

.. code-block:: bash

   pip install ".[openmm]"

Follow :doc:`the OpenMM example </guide/openmm>` to attach it to a topology.

.. _nvalchemi-installation:

NVIDIA ALCHEMI Toolkit
^^^^^^^^^^^^^^^^^^^^^^

The `NVIDIA ALCHEMI Toolkit <https://github.com/NVIDIA/nvalchemi-toolkit>`__
runs batched simulations with TACE. Use Python 3.11+:

.. code-block:: bash

   pip install ".[nvalchemi]"

Use the :doc:`NVIDIA ALCHEMI Toolkit model wrapper </guide/nvalchemi>` for inference. For
neighbor lists alone, see :ref:`install-neighbors`.

.. _install-aoti:

AOTInductor (AOTI)
^^^^^^^^^^^^^^^^^^

For compiled inference with ASE or TorchSim, use PyTorch ``>=2.13``.
No separate TACE extra is required. Export a trained model on the intended target:

.. code-block:: bash

   tace-export-eval -m model.pt --backend aoti --device cuda -o model.pt2

See :ref:`tace-export-tutorial` to load and check the package. For LAMMPS,
export an :ref:`ML-IAP loader <install-mliap>` instead.

.. _install-extras:

Optional dependencies
---------------------

.. _install-les:

Latent Ewald Summation (LES)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

TACE includes a native latent multipole Ewald solver. No additional package
is required; see :doc:`TACE-LES </guide/les>`.

.. _install-time-reversal:

Time-reversal e3nn (T-e3nn)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

For :doc:`magnetic models </guide/mTACE>` that require time-reversal parity,
install the `time-reversal branch <https://github.com/xvzemin/e3nn/tree/time-reversal>`__,
adapted from `T-e3nn <https://github.com/Hongyu-yu/T-e3nn>`__. This replaces
``e3nn`` in the active environment; nonmagnetic models do not need it.

.. code-block:: bash

   pip install --force-reinstall --no-deps "e3nn @ git+https://github.com/xvzemin/e3nn.git@time-reversal"

.. _install-spb:

SPACE physical basis
^^^^^^^^^^^^^^^^^^^^

The `physical-basis package <https://pypi.org/project/physical-basis/>`__ supplies
the :doc:`spb radial basis </model/radial>`. The ``ejn`` basis does not
need this package.

.. code-block:: bash

   pip install ".[spb]"

.. _install-d3:

DFT-D3 dispersion
^^^^^^^^^^^^^^^^^

`torch-dftd <https://github.com/pfnet-research/torch-dftd>`__ adds a D3
dispersion correction to an :doc:`ASE calculator </guide/ase>`. Install it
only if this correction is not already included in the fitted energies:

.. code-block:: bash

   pip install ".[d3]"

.. _install-vesin:

Vesin neighbor lists
^^^^^^^^^^^^^^^^^^^^

TACE includes ``matscipy`` for CPU neighbor lists. To use
`Vesin <https://github.com/Luthaf/vesin>`__ instead, install it and set
``dataset.neighborlist_backend: vesin``:

.. code-block:: bash

   pip install vesin

.. _install-neighbors:

NVIDIA ALCHEMI Toolkit-Ops
^^^^^^^^^^^^^^^^^^^^^^^^^^

TACE installs the `NVIDIA ALCHEMI Toolkit-Ops
<https://github.com/NVIDIA/nvalchemi-toolkit-ops>`__ (``nvalchemi-toolkit-ops``)
by default on Python 3.11–3.14, except on Intel Macs. The default
``alchemiops`` backend builds graphs on CUDA or CPU. On other Python versions
and Intel Macs, TACE uses ``matscipy`` when Ops is unavailable.

The full :ref:`NVIDIA ALCHEMI Toolkit <nvalchemi-installation>` is
optional. See :doc:`/guide/neighbor_list` to select a backend.

.. _install-tracking:

Experiment tracking
^^^^^^^^^^^^^^^^^^^

For the optional `Weights & Biases <https://docs.wandb.ai/>`__ logger,
run ``pip install wandb`` and select it in the
:ref:`logger configuration <config-logger>`. The default training
logger does not need it.

.. _install-dev:

Developer tools
^^^^^^^^^^^^^^^

To run the test suite and check formatting, install pytest and Ruff:

.. code-block:: bash

   pip install -e ".[dev]"
