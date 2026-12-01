TACE documentation
==================

TACE trains atomistic models to predict energies, forces and other physical
properties. You can also use a released potential without fitting a model.
:doc:`Install TACE <install/install>`, then choose a task:

.. grid:: 1 1 2 2
   :gutter: 2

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

Already have a trained model? :doc:`Convert between spherical and Cartesian
representations <guide/conversion>` or :doc:`export for inference <guide/acceleration>`.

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
