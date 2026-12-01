.. _installation:

Installation
============

Check the :ref:`system and device requirements <install-requirements>` before
choosing an installation below.

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Install TACE
      :link: install-core
      :link-type: ref

      Install TACE from PyPI or source.

   .. grid-item-card:: Accelerate a model
      :link: install-accelerators
      :link-type: ref

      Use EQX, OpenEquivariance, CuEquivariance or LunaEquivariance.

   .. grid-item-card:: Run inference or MD
      :link: install-engines
      :link-type: ref

      Choose ASE, TorchSim, LAMMPS, OpenMM, NValCHEMI or compiled PyTorch inference.

   .. grid-item-card:: Add a model or data dependency
      :link: install-extras
      :link-type: ref

      Enable long-range interactions, magnetic symmetry, radial bases or neighbor lists.

.. _install-requirements:

System and device requirements
------------------------------

**Operating systems:** TACE is designed to run on Linux, macOS and Windows.
Only Linux is supported for the full feature set. On macOS and Windows, only
basic PyTorch model inference is guaranteed. Some acceleration backends may
work, but the full range of acceleration options is generally unavailable.

**Devices:** TACE supports CPUs and CUDA-enabled NVIDIA GPUs. Some features
require CUDA. Other GPU backends, including Apple MPS and AMD ROCm, are not
guaranteed to work.

**Software:** TACE v0.2.5 and later require Python 3.10 or newer and support
PyTorch versions newer than 2.4. We recommend **PyTorch 2.13 or later**,
which can substantially speed up training and inference.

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

To try the installation, :doc:`predict silicon energy and forces </start/predict>`
or :doc:`choose training data </start/data>`.
Run the ``pip install ".[extra]"`` commands below **from the checkout root**.
For a PyPI installation use ``tace[extra]`` only if that release provides
the extra. For example, `v0.2.4 <https://pypi.org/project/TACE/0.2.4/>`__
does not include Foundation or the ``spb`` extra.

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
environment switch is needed. EQX selects CUDA on an available NVIDIA GPU
and PyTorch otherwise. Native CUDA kernels need a compatible CUDA toolkit
and C++ compiler; CPU execution needs no CUDA toolkit.

.. _install-foundation:

EquivariantX Foundation
^^^^^^^^^^^^^^^^^^^^^^^

`EquivariantX Foundation <https://github.com/xvzemin/tace/tree/main/equivariantx_foundation>`__
provides model-specific training and inference plans. It is **also bundled**.
It installs on CPU, but executing a plan requires NVIDIA CUDA. Use
``tace-fast-train -cn tace.yaml`` for a supported model; ordinary training
continues to use ``tace-train``. See :doc:`/guide/acceleration`.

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

`LunaEquivariance <https://github.com/HPC-AI-Team/LunaEquivariance>`__ accelerates
supported spherical tensor-product convolutions. Use Linux, an NVIDIA GPU
with compute capability 8.0+ and a CUDA toolkit matching PyTorch's CUDA major version.

.. code-block:: bash

   pip install ".[luna]"

Enable for a run: ``TACE_USE_EQX=0 TACE_USE_LUNA=1 tace-train -cn tace.yaml``.

.. _install-engines:

Inference and simulation engines
--------------------------------

ASE
^^^

`ASE <https://docs.ase-lib.org/>`__ is included in the base installation. Use
``TACEAseCalc`` to calculate energy and forces, relax a structure or run
dynamics. Start with the :doc:`first prediction </start/predict>`.

TorchSim
^^^^^^^^

`TorchSim <https://torchsim.github.io/torch-sim/>`__ runs batched atomistic
simulations. Install the TACE adapter's dependency (``torch-sim-atomistic>=0.6.1``):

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

This does **not** install the LAMMPS executable. Use a :doc:`CUDA Kokkos build
with ML-IAP <lammps>`, then :doc:`export the loader and check it with run 0
</guide/lammps>`. Multi-rank GPU runs require CUDA-aware MPI.

OpenMM
^^^^^^

`OpenMM-ML <https://github.com/openmm/openmm-ml>`__ makes a TACE ASE calculator
available as a potential in an OpenMM system:

.. code-block:: bash

   pip install ".[openmm]"

Follow :doc:`the OpenMM example </guide/openmm>` to attach it to a topology.

.. _nvalchemi-installation:

NValCHEMI
^^^^^^^^^

The `NVIDIA ALCHEMI Toolkit <https://github.com/NVIDIA/nvalchemi-toolkit>`__
runs batched simulations with TACE. Use Python 3.11+:

.. code-block:: bash

   pip install ".[nvalchemi]"

Use the :doc:`NValCHEMI model wrapper </guide/nvalchemi>` for inference. For
neighbor lists alone, see :ref:`install-neighbors`.

AOTInductor (AOTI)
^^^^^^^^^^^^^^^^^^

For compiled inference with ASE or TorchSim, use PyTorch **2.13+**; there is
no separate TACE extra. Export a trained model on the intended target:

.. code-block:: bash

   tace-export-eval -m model.pt --backend aoti --device cuda -o model.pt2

See :ref:`tace-export-tutorial` to load and check the package. For LAMMPS,
export an :ref:`ML-IAP loader <install-mliap>` instead.

.. _install-extras:

Model and data dependencies
---------------------------

Latent Ewald Summation (LES)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

`LES <https://github.com/ChengUCB/les>`__ adds long-range electrostatics to
:doc:`TACE-LES </guide/les>`. Install the supported upstream version:

.. code-block:: bash

   pip install git+https://github.com/ChengUCB/les.git@v0.2.0
   python -c "from les import Les"

HyFF
^^^^

Install the official HyFF V1.5 package only for models with
:ref:`HyFF long-range energy <hyff-long-range>`. Use Linux and Python 3.11 or newer
with a compatible PyTorch and Triton installation. Model weights are not required.

.. code-block:: console

   pip install "git+https://github.com/Tencent-Hunyuan/Hyra-results.git@0290b818c775c0aea3048edcc4dce1867561cc1d#subdirectory=AI4Science/hyff"
   python -c "from hyff.models.hyff_next import ConservativeLongRange"

Time-reversal e3nn (T-e3nn)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

For :doc:`magnetic models </guide/mTACE>` that require time-reversal parity,
install the `time-reversal branch <https://github.com/xvzemin/e3nn/tree/time-reversal>`__,
adapted from `T-e3nn <https://github.com/Hongyu-yu/T-e3nn>`__. This replaces
``e3nn`` in the active environment; nonmagnetic models do not need it.

.. code-block:: bash

   pip install --force-reinstall --no-deps "e3nn @ git+https://github.com/xvzemin/e3nn.git@time-reversal"

SPACE physical basis
^^^^^^^^^^^^^^^^^^^^

The `physical-basis package <https://pypi.org/project/physical-basis/>`__ supplies
the :doc:`spb radial basis </concepts/radial>`. The ``ejn`` basis does not
need this package.

.. code-block:: bash

   pip install ".[spb]"

DFT-D3 dispersion
^^^^^^^^^^^^^^^^^

`torch-dftd <https://github.com/pfnet-research/torch-dftd>`__ adds a D3
dispersion correction to an :doc:`ASE calculator </guide/ase>`. Install it
only if this correction is not already included in the fitted energies:

.. code-block:: bash

   pip install ".[d3]"

Vesin neighbor lists
^^^^^^^^^^^^^^^^^^^^

The default CPU neighbor list uses ``matscipy``, already included. To use
`Vesin <https://github.com/Luthaf/vesin>`__ instead, install it and set
``dataset.neighborlist_backend: vesin``:

.. code-block:: bash

   pip install vesin

.. _install-neighbors:

ALCHEMI neighbor lists
^^^^^^^^^^^^^^^^^^^^^^

For batched graph construction, install the `ALCHEMI operators
<https://github.com/NVIDIA/nvalchemi-toolkit-ops>`__ (Python 3.11+) and set
``dataset.neighborlist_backend: alchemiops``. The simulation toolkit is not required:

.. code-block:: bash

   pip install nvalchemi-toolkit-ops

To install both optional neighbor-list backends and the full toolkit, use
``pip install ".[nl]"``. See :doc:`/guide/neighbor_list` to select a
backend for training or inference.

HORM dataset download
^^^^^^^^^^^^^^^^^^^^^

`KaggleHub <https://github.com/Kaggle/kagglehub>`__ is used by the
:doc:`HORM download script </start/data>`, not by HIP-TACE training:

.. code-block:: bash

   pip install "kagglehub>=1.0.2"

Experiment tracking
^^^^^^^^^^^^^^^^^^^

For the optional `Weights & Biases <https://docs.wandb.ai/>`__ logger,
run ``pip install wandb`` and select it in the
:doc:`logger configuration </guide/details/logger>`. The default training
logger does not need it.

Developer tools
^^^^^^^^^^^^^^^

To run the test suite and check formatting, install pytest and Ruff:

.. code-block:: bash

   pip install -e ".[dev]"

.. toctree::
   :hidden:
   :maxdepth: 1

   lammps
