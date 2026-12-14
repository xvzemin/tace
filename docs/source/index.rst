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

   .. rubric:: :doc:`Installation <install/install>`

   :ref:`Python and PyTorch <install-requirements>` ·
   :ref:`Accelerators <install-accelerators>` ·
   :doc:`LAMMPS <install/lammps>`

   .. rubric:: :doc:`Tutorials <guide/guide>`

   :doc:`Training <guide/training>` · :doc:`Fine-tuning <guide/finetune>` ·
   :doc:`Export <guide/checkpoint>` · :doc:`Acceleration <guide/acceleration>` ·
   :doc:`ASE <guide/ase>`

   .. rubric:: :doc:`Models <model/model>`

   :doc:`Representations <model/representations>` ·
   :doc:`Interaction <model/inter>` · :doc:`Product <model/prod>` ·
   :doc:`Readout <model/readout>`

   .. rubric:: :doc:`EquivariantX <equivariantx>`

   :doc:`O(3) <equivariantx/api/o3>` · :doc:`O(2) <equivariantx/api/o2>` ·
   :doc:`Cartesian O(3) <equivariantx/api/co3>` ·
   :doc:`Cartesian O(2) <equivariantx/api/co2>`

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
