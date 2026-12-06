TACE documentation
==================

.. container:: tace-hero

   .. rubric:: From atomic structure to energy and forces

   TACE uses **atomic cluster expansion** with spherical or irreducible
   Cartesian tensors. TECE also expands the environment of each edge. Use a
   released potential on your structures, or train one from reference calculations.

   :doc:`Install TACE <install/install>` · :doc:`Browse the tutorials <guide/guide>`

What would you like to do?
--------------------------

.. grid:: 1 1 2 2
   :gutter: 2
   :class-container: tace-cards

   .. grid-item-card:: :octicon:`graph;1em;sd-text-primary` Predict energy and forces
      :link: start/predict
      :link-type: doc

      Load a released potential and make a first prediction for silicon on CPU.

   .. grid-item-card:: :octicon:`mortar-board;1em;sd-text-success` Train your first model
      :link: start/data
      :link-type: doc

      Choose labeled structures, train on BaTiO₃, and use the resulting checkpoint.

   .. grid-item-card:: :octicon:`sliders;1em;sd-text-info` Fine-tune a released model
      :link: guide/finetune
      :link-type: doc

      Start from existing weights, freeze layers or train low-rank adapters.

   .. grid-item-card:: :octicon:`pulse;1em;sd-text-secondary` Run a simulation
      :link: guide/deployment
      :link-type: doc

      Choose an ASE calculator, a TorchSim model or a LAMMPS ML-IAP loader.

Already have a checkpoint? :doc:`Resume training <guide/training>`,
:doc:`convert between spherical and Cartesian tensors <guide/conversion>` or
:doc:`export for inference <guide/checkpoint>`.

Documentation
-------------

.. toctree::
   :maxdepth: 1

   install/install
   start/index
   guide/guide
   reference/index
   concepts/index
   development/index

:doc:`Citation <reference/citation>` ·
:doc:`Publications <reference/publications>` ·
`Source repository <https://github.com/xvzemin/tace>`__ ·
`Runnable examples <https://github.com/xvzemin/tace/tree/main/example>`__
