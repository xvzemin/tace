:html_theme.sidebar_secondary.remove:

Tensor Atomic/Edge Cluster Expansion
====================================

TACE and TECE predict energies, forces and virials/stresses with strong physical 
priors and inductive biases to enhance extrapolation capability. It performs 
Atomic Cluster Expansion and Edge Cluster Expansion based on spherical tensors 
or irreducible Cartesian tensors, with an optional attention architecture.

.. rst-class:: tace-actions

* :doc:`Install TACE <installation/index>`
* :doc:`Foundation models <tutorials/foundation>`
* :doc:`Train a model <tutorials/training/index>`

.. image:: ../../figures/arch.svg
   :alt: TACE and TECE architecture with global O(3) and local O(2) representations in spherical and Cartesian spaces.
   :class: tace-architecture

Documentation
-------------

.. important::

   Use the documentation that matches your installed version of TACE.
   In most cases:

   * For ``pip install tace`` from PyPI, see `stable <https://tace.readthedocs.io/en/stable/>`__.
   * For a source installation from the ``main`` branch, see `latest <https://tace.readthedocs.io/en/latest/>`__.

.. container:: tace-directory

   .. container:: tace-section

      .. rubric:: :doc:`Installation <installation/index>`

      :ref:`Core installation <install-core>`
         * :ref:`install-requirements`
         * :ref:`Step 1: Create a Python environment <choose-python-and-pytorch>`
         * :ref:`Step 2: Install TACE <install-verify>`

      Included with TACE
         * :ref:`CUDA acceleration <execution-plans>`
         * :ref:`NVIDIA ALCHEMI Toolkit-Ops <install-neighbors>`
         * :ref:`ASE <install-ase>`

      :ref:`Inference engines <install-engines>`
         * :ref:`TorchSim <install-torchsim>`
         * :ref:`LAMMPS ML-IAP <install-mliap>`
         * :ref:`NVIDIA ALCHEMI Toolkit <nvalchemi-installation>`
         * :ref:`OpenMM <install-openmm>`

      :ref:`Operators <install-accelerators>`
         * :ref:`EquivariantX <install-eqx>`
         * :ref:`OpenEquivariance <install-oeq>`
         * :ref:`cuEquivariance <install-cueq>`
         * :ref:`LunaEquivariance <install-luna>`

      :ref:`Misc <install-extras>`
         * :ref:`T-e3nn <install-time-reversal>`
         * :ref:`SPACE physical basis <install-spb>`
         * :ref:`DFT-D3 <install-d3>`
         * :ref:`Vesin neighbor lists <install-vesin>`
         * :ref:`Weights & Biases <install-tracking>`
         * :ref:`TensorBoard <install-tensorboard>`
         * :ref:`Developer tools <install-dev>`
         * :ref:`build-docs`

   .. container:: tace-section

      .. rubric:: :doc:`Tutorials <tutorials/index>`

      Using and training models
         * :doc:`Foundation models <tutorials/foundation>`
         * :ref:`Dataset downloads <dataset-downloads>`
         * :doc:`Training <tutorials/training/index>`
         * :doc:`Fine-tuning <tutorials/training/fine_tuning>`
         * :doc:`tutorials/training/distillation`
         * :doc:`tutorials/training/conversion`
         * :doc:`tutorials/training/large_scale`

      Training configuration
         * :doc:`Overview <tutorials/configuration/index>`
         * :doc:`Dataset <tutorials/configuration/dataset>`
         * :doc:`Model <tutorials/configuration/model>`
         * :doc:`Loss functions <tutorials/configuration/loss>`
         * :doc:`Optimization <tutorials/configuration/optimization>`
         * :doc:`Trainer <tutorials/configuration/trainer>`

      Acceleration and deployment
         * :doc:`Acceleration <tutorials/deployment/acceleration>`
         * :ref:`AOTInductor export <tace-export-tutorial>`
         * :doc:`ASE calculator <tutorials/deployment/ase>`
         * :doc:`TorchSim <tutorials/deployment/torchsim>`
         * :ref:`Build LAMMPS <build-lammps>`
         * :ref:`LAMMPS ML-IAP <lammps-check>`
         * :doc:`NVIDIA ALCHEMI Toolkit <tutorials/deployment/nvalchemi>`
         * :doc:`OpenMM <tutorials/deployment/openmm>`

      Extensions
         * :doc:`mTACE <tutorials/extensions/mtace>`
         * :doc:`HIP-TACE <tutorials/extensions/hip_tace>`

      Reference
         * :doc:`Data formats, labels and units <tutorials/reference/properties>`
         * :doc:`Neighbor lists <tutorials/reference/neighbor_list>`
         * :doc:`Command line <tutorials/reference/command_line>`
         * :doc:`Environment variables <tutorials/reference/environment_variables>`

   .. container:: tace-section

      .. rubric:: :doc:`Models <models/index>`

      Architecture
         * :ref:`Layer structure <model-architecture>`
         * :doc:`Representations <models/representations>`
         * :ref:`Legacy blocks <legacy-blocks>`
         * :doc:`Short-range interactions <models/short_range>`

      Building blocks
         * :doc:`Embedding <models/embedding>`
         * :doc:`Radial basis and cutoff <models/radial>`
         * :doc:`Interaction <models/interaction>`
         * :doc:`Product <models/product>`
         * :doc:`Normalization <models/normalization>`
         * :doc:`Readout <models/readout>`

   .. container:: tace-section

      .. rubric:: :doc:`EquivariantX <equivariantx/index>`

      Representation spaces
         .. rst-class:: tace-pairs

         * :doc:`Spherical O(3) <equivariantx/api/o3>`
         * :doc:`Spherical O(2) <equivariantx/api/o2>`
         * :doc:`Cartesian O(3) <equivariantx/api/co3>`
         * :doc:`Cartesian O(2) <equivariantx/api/co2>`

      :ref:`Operator API <equivariantx-api>`
         .. rst-class:: tace-pairs

         * :doc:`Installation <equivariantx/installation>`
         * :doc:`Neural networks <equivariantx/api/nn>`
         * :doc:`Convolution weights <equivariantx/api/convolutions>`
         * :doc:`Utilities <equivariantx/api/tools>`

.. toctree::
   :hidden:
   :maxdepth: 2

   installation/index
   tutorials/index
   models/index
   equivariantx/index

.. rst-class:: tace-resources

:doc:`Citation <tutorials/reference/citation>` ·
:doc:`For developers <tutorials/reference/development>` ·
`Examples <https://github.com/xvzemin/tace/tree/main/examples>`__ ·
`GitHub <https://github.com/xvzemin/tace>`__
