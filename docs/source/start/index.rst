Get Started
===========

After :doc:`installation </install/install>`, :doc:`inspect one labeled structure
<data>`: its energy belongs to the cell, while each atom has its own force.
Then choose a route. Both run on CPU.

.. grid:: 1 1 2 2
   :gutter: 2
   :class-container: tace-cards

   .. grid-item-card:: :octicon:`graph;1em` Predict with released weights
      :link: predict
      :link-type: doc

      Build a two-atom silicon cell in ASE. Get its energy and forces without
      preparing a dataset.

   .. grid-item-card:: :octicon:`mortar-board;1em` Train on the bundled dataset
      :link: train
      :link-type: doc

      Fit one epoch on the bundled BaTiO₃ structures. Export the checkpoint
      and compare its predictions with the held-out labels.

Working with your own structures? Go to :doc:`/guide/data`. For the other
models and simulation engines, see the :doc:`tutorials </guide/guide>`.

.. toctree::
   :hidden:
   :maxdepth: 1

   data
   predict
   train
