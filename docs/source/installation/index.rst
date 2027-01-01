.. _installation:

Installation
============

.. _install-requirements:
.. _system-and-device-requirements:
.. _system-and-hardware:
.. _system-and-hardware-software:

Requirements
------------

Operating system
^^^^^^^^^^^^^^^^

.. tab-set::

   .. tab-item:: Linux

      Training and inference are supported. No specific distribution is required.

   .. tab-item:: macOS

      Use native ``arm64`` Python on Apple silicon for CPU inference.
      Intel Macs are not supported.

   .. tab-item:: Windows

      Basic inference is available on Windows versions supported by PyTorch.

Hardware
^^^^^^^^

.. tab-set::

   .. tab-item:: NVIDIA

      Use CUDA-enabled PyTorch. Native kernels also require the CUDA toolkit,
      a C++ compiler and Ninja.

   .. tab-item:: CPU

      TACE uses the CPU when CUDA is unavailable.

   .. tab-item:: AMD

      Not currently supported.

   .. tab-item:: DCU

      Not currently supported.

Software
^^^^^^^^

* **Python:** ``>=3.12,<3.14``
* **PyTorch:** ``>=2.4``, or ``>=2.13`` for :ref:`AOTInductor <tace-export-tutorial>`

.. _install-core:
.. _choose-python-and-pytorch:

Step 1: Create a Python environment
-----------------------------------

.. tab-set::

   .. tab-item:: micromamba

      .. code-block:: bash

         micromamba create -n tace python=3.13
         micromamba activate tace

   .. tab-item:: uv

      .. code-block:: bash

         uv venv --python 3.13 --seed
         source .venv/bin/activate

   .. tab-item:: conda

      .. code-block:: bash

         conda create -n tace python=3.13
         conda activate tace

.. _install-verify:
.. _install-neighbors:
.. _install-ase:

Step 2: Install TACE
--------------------

.. tab-set::

   .. tab-item:: PyPI

      Install the `published release <https://pypi.org/project/tace/>`__:

      .. code-block:: bash

         pip install tace

   .. tab-item:: From source

      Use the current checkout for the latest changes and bundled examples:

      .. code-block:: bash

         git clone https://github.com/xvzemin/tace.git
         cd tace
         pip install .

.. _optional-components:

Optional installation
---------------------

.. container:: tace-directory tace-install-options

   .. container:: tace-section

      .. rubric:: :ref:`Inference engines <install-engines>`

      * :ref:`TorchSim <install-torchsim>`
      * :ref:`LAMMPS ML-IAP <install-mliap>`
      * :ref:`NVIDIA ALCHEMI Toolkit <nvalchemi-installation>`
      * :ref:`OpenMM <install-openmm>`

   .. container:: tace-section

      .. rubric:: :ref:`Operators <install-accelerators>`

      * :ref:`EquivariantX <install-eqx>`
      * :ref:`OpenEquivariance <install-oeq>`
      * :ref:`cuEquivariance <install-cueq>`
      * :ref:`LunaEquivariance <install-luna>`

   .. container:: tace-section

      .. rubric:: :ref:`Misc <install-extras>`

      * :ref:`T-e3nn <install-time-reversal>`
      * :ref:`SPACE physical basis <install-spb>`
      * :ref:`DFT-D3 <install-d3>`
      * :ref:`Vesin neighbor lists <install-vesin>`
      * :ref:`Weights & Biases <install-tracking>`
      * :ref:`TensorBoard <install-tensorboard>`
      * :ref:`Developer tools <install-dev>`
      * :ref:`build-docs`

Choose **Extra** to install TACE with the selected feature, or **Packages**
to add its dependencies to an existing installation. From a source checkout,
replace ``tace[...]`` with ``.[...]``.

.. _install-engines:
.. _inference-engines:
.. _install-torchsim:

TorchSim
^^^^^^^^

`TorchSim <https://torchsim.github.io/torch-sim/>`__ runs batched atomistic
simulations and requires PyTorch ``>=2.13``.

.. pip-install:: torchsim

Use :doc:`TACETorchSimCalc </tutorials/deployment/torchsim>` to evaluate a batch of structures.

.. _install-mliap:

LAMMPS ML-IAP
^^^^^^^^^^^^^

For `LAMMPS ML-IAP <https://docs.lammps.org/pair_mliap.html>`__, install
CuPy and Cython for the CUDA major version of your PyTorch build:

.. tab-set::

   .. tab-item:: CUDA 12
      :sync: cuda12

      .. pip-install:: lammps12

   .. tab-item:: CUDA 13
      :sync: cuda13

      .. pip-install:: lammps13

Next, :ref:`build LAMMPS from source <build-lammps>` in the same Python environment.

.. _nvalchemi-installation:

NVIDIA ALCHEMI Toolkit
^^^^^^^^^^^^^^^^^^^^^^

The `NVIDIA ALCHEMI Toolkit <https://github.com/NVIDIA/nvalchemi-toolkit>`__
runs batched simulations with TACE.

.. pip-install:: nvalchemi

Use the :doc:`NVIDIA ALCHEMI Toolkit model wrapper </tutorials/deployment/nvalchemi>` for inference. For
neighbor lists alone, use the :ref:`included Ops package <install-neighbors>`.

.. _install-openmm:

OpenMM
^^^^^^

`OpenMM-ML <https://github.com/openmm/openmm-ml>`__ makes a TACE ASE calculator
available as a potential in an OpenMM system:

.. pip-install:: openmm

Follow :doc:`the OpenMM example </tutorials/deployment/openmm>` to attach it to a topology.

.. _install-accelerators:
.. _operators:
.. _install-eqx:

EquivariantX (EQX)
^^^^^^^^^^^^^^^^^^

TACE includes :doc:`EquivariantX </equivariantx/index>` and enables it by default.
No separate installation is required.

.. _install-oeq:

OpenEquivariance (OEQ)
^^^^^^^^^^^^^^^^^^^^^^

`OpenEquivariance <https://github.com/PASSIONLab/OpenEquivariance>`__ accelerates
supported tensor-product convolutions.

.. pip-install:: oeq

Enable for a run: ``TACE_USE_EQX=0 TACE_USE_OEQ=1 tace-train -cn tace.yaml``.

.. _install-cueq:

cuEquivariance (CuEq)
^^^^^^^^^^^^^^^^^^^^^

`cuEquivariance <https://github.com/NVIDIA/cuEquivariance>`__ provides NVIDIA
kernels for supported convolutions and MACE-style symmetric contractions.
Choose the tab matching your PyTorch CUDA build.

.. tab-set::

   .. tab-item:: CUDA 12
      :sync: cuda12

      .. pip-install:: cueq12

   .. tab-item:: CUDA 13
      :sync: cuda13

      .. pip-install:: cueq13

Enable for a run: ``TACE_USE_EQX=0 TACE_USE_CUE=1 tace-train -cn tace.yaml``.

.. _install-luna:

LunaEquivariance
^^^^^^^^^^^^^^^^

`LunaEquivariance <https://github.com/HPC-AI-Team/LunaEquivariance>`__ 0.4.0 or
newer fuses the last radial Linear into spherical CGTP convolutions. Use Linux,
PyTorch 2.8 or newer, an NVIDIA GPU with compute capability 8.0+ and a CUDA
toolkit matching PyTorch's CUDA major version.

.. pip-install:: luna

Enable for a run: ``TACE_USE_LUNA=1 tace-train -cn tace.yaml``.

.. _install-extras:
.. _misc:
.. _install-time-reversal:

Time-reversal e3nn (T-e3nn)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

For :doc:`magnetic models </tutorials/extensions/mtace>` that require time-reversal parity,
install the `time-reversal branch <https://github.com/xvzemin/e3nn/tree/time-reversal>`__,
adapted from `T-e3nn <https://github.com/Hongyu-yu/T-e3nn>`__. This replaces
``e3nn`` in the active environment; nonmagnetic models do not need it.

.. code-block:: bash

   pip install --force-reinstall --no-deps "e3nn @ git+https://github.com/xvzemin/e3nn.git@time-reversal"

.. _install-spb:

SPACE physical basis
^^^^^^^^^^^^^^^^^^^^

The `physical-basis package <https://pypi.org/project/physical-basis/>`__ supplies
the :doc:`spb radial basis </models/radial>`. The ``ejn`` basis does not
need this package.

.. pip-install:: spb

.. _install-d3:

DFT-D3 dispersion
^^^^^^^^^^^^^^^^^

`torch-dftd <https://github.com/pfnet-research/torch-dftd>`__ adds a D3
dispersion correction to an :doc:`ASE calculator </tutorials/deployment/ase>`. Install it
only if this correction is not already included in the fitted energies:

.. pip-install:: d3

.. _install-vesin:

Vesin neighbor lists
^^^^^^^^^^^^^^^^^^^^

TACE includes ``matscipy`` for CPU neighbor lists. To use
`Vesin <https://github.com/Luthaf/vesin>`__ instead, install it and set
``dataset.neighborlist_backend: vesin``:

.. pip-install:: nl

.. _install-tracking:
.. _experiment-tracking:

Weights & Biases
^^^^^^^^^^^^^^^^

To track runs with `Weights & Biases <https://docs.wandb.ai/>`__, install
the optional package and :ref:`configure the logger <config-logger>`.

.. pip-install:: wandb

.. _install-tensorboard:

TensorBoard
^^^^^^^^^^^

To visualize training metrics locally, install the optional TensorBoard
package and :ref:`configure the logger <config-logger>`.

.. pip-install:: tensorboard

.. _build-docs:

Build the documentation
^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   git clone https://github.com/xvzemin/tace.git
   cd tace/docs
   pip install -r requirements.txt

.. tab-set::

   .. tab-item:: HTML

      .. code-block:: bash

         make html

   .. tab-item:: LaTeX

      .. code-block:: bash

         make latex

.. _install-dev:

Developer tools
^^^^^^^^^^^^^^^

From the repository root, install the test and documentation dependencies:

.. pip-install:: dev,spb,torchsim
   :editable:

Run both test suites:

.. code-block:: bash

   pytest tests -q
   pytest equivariantx/tests -q

