:html_theme.sidebar_secondary.remove:

Tensor Atomic/Edge Cluster Expansion
====================================

TACE and TECE predict energies, forces and stresses from atomic structures.
Both represent features in spherical or Cartesian space. TACE expands the
environment of each atom. TECE also describes the environment of each edge.

.. rst-class:: tace-actions

* :doc:`Install TACE <install/install>`
* :doc:`Foundation models <guide/foundation>`
* :doc:`Train a model <guide/training>`

.. image:: ../../figures/arch.svg
   :alt: TACE and TECE architecture with global O(3) and local O(2) representations in spherical and Cartesian spaces.
   :class: tace-architecture

Documentation
-------------

.. container:: tace-directory

   .. container:: tace-section

      .. rubric:: :doc:`Installation <install/install>`

      :ref:`Core installation <install-core>`
         * :ref:`Requirements <install-requirements>`
         * :ref:`Python environment <choose-python-and-pytorch>`
         * :ref:`Install and verify TACE <install-verify>`

      :ref:`Acceleration backends <install-accelerators>`
         .. rst-class:: tace-pairs

         * :ref:`EquivariantX <install-eqx>`
         * :ref:`OpenEquivariance <install-oeq>`
         * :ref:`CuEquivariance <install-cueq>`
         * :ref:`LunaEquivariance <install-luna>`

      :ref:`Inference and simulation engines <install-engines>`
         * :ref:`ASE <install-ase>`
         * :ref:`TorchSim <install-torchsim>`
         * :ref:`LAMMPS ML-IAP <install-mliap>`
         * :ref:`OpenMM <install-openmm>`
         * :ref:`NVIDIA ALCHEMI Toolkit <nvalchemi-installation>`
         * :ref:`AOTInductor <install-aoti>`

      :ref:`Optional dependencies <install-extras>`
         * :ref:`LES <install-les>`
         * :ref:`T-e3nn <install-time-reversal>`
         * :ref:`SPACE physical basis <install-spb>`
         * :ref:`DFT-D3 <install-d3>`
         * :ref:`Vesin neighbor lists <install-vesin>`
         * :ref:`NVIDIA ALCHEMI Toolkit-Ops <install-neighbors>`

      Tracking and development
         * :ref:`Weights & Biases <install-tracking>`
         * :ref:`Developer tools <install-dev>`

   .. container:: tace-section

      .. rubric:: :doc:`Tutorials <guide/guide>`

      Using and training models
         * :doc:`Foundation models <guide/foundation>`
         * :doc:`Training <guide/training>`
         * :ref:`Dataset downloads <dataset-downloads>`
         * :doc:`Fine-tuning <guide/finetune>`
         * :doc:`Checkpoints and export <guide/checkpoint>`
         * :doc:`Basis conversion <guide/conversion>`

      Training configuration
         * :doc:`Overview <guide/details/configuration>`
         * :doc:`Dataset <guide/details/dataset>`
         * :doc:`Model <guide/details/model>`
         * :doc:`Optimization <guide/details/optimization>`
         * :doc:`Trainer <guide/details/trainer>`

      Acceleration and deployment
         * :doc:`Acceleration <guide/acceleration>`
         * :doc:`ASE calculator <guide/ase>`
         * :ref:`Build LAMMPS <build-lammps>`
         * :ref:`LAMMPS ML-IAP <lammps-check>`
         * :doc:`TorchSim <guide/torchSim>`
         * :doc:`OpenMM <guide/openmm>`
         * :doc:`NVIDIA ALCHEMI Toolkit <guide/nvalchemi>`

      Extensions
         * :doc:`mTACE <guide/mTACE>`
         * :doc:`TACE-LES <guide/les>`
         * :doc:`HIP-TACE <guide/hip_tace>`

      Reference
         * :doc:`Data formats, labels and units <reference/properties>`
         * :doc:`Neighbor lists <guide/neighbor_list>`
         * :doc:`Command line <guide/scripts>`
         * :doc:`Environment variables <guide/environment_variables>`

   .. container:: tace-section

      .. rubric:: :doc:`Models <model/model>`

      Architecture
         * :ref:`Layer structure <model-architecture>`
         * :doc:`Representations <model/representations>`
         * :ref:`Legacy blocks <legacy-blocks>`
         * :doc:`Short-range interactions <model/short_range>`
         * :doc:`Long-range interactions <model/les>`

      Building blocks
         * :doc:`Embedding <model/embedding>`
         * :doc:`Radial basis and cutoff <model/radial>`
         * :doc:`Interaction <model/inter>`
         * :doc:`Product <model/prod>`
         * :doc:`Normalization <model/normalization>`
         * :doc:`Readout <model/readout>`

   .. container:: tace-section

      .. rubric:: :doc:`EquivariantX <equivariantx>`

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

   install/install
   guide/guide
   model/model
   equivariantx

.. rst-class:: tace-resources

:doc:`Citation <reference/citation>` · :doc:`Publications <reference/publications>` ·
:doc:`For developers <development/index>` ·
`Examples <https://github.com/xvzemin/tace/tree/main/examples>`__ ·
`GitHub <https://github.com/xvzemin/tace>`__
