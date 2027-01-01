.. _neighbor-lists:

Neighbor lists
==============

.. container:: tace-choices

   Search

   ``alchemiops``
      Packed float64 geometry on CUDA or CPU (default).

   ``matscipy``
      CPU neighbor search included with TACE.

   ``ase``
      ASE's CPU implementation.

   ``vesin``
      Optional CPU backend. :ref:`Install Vesin <install-vesin>`.

.. _training-neighbor-lists:

Training
--------

Set ``dataset.neighborlist_backend`` in
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`.
The default uses :ref:`NVIDIA ALCHEMI Toolkit-Ops <install-neighbors>`,
not the full toolkit. For offline construction, ``graph_batch_size`` counts
structures per device, independently of the training batch.

Completed graphs reuse their stored edges. To rebuild with another backend,
use a new ``shard_dirs`` directory. See :ref:`graph-storage`.

Inference
---------

* :ref:`ASE <ase-neighbor-lists>` and :doc:`../deployment/openmm`: set
  ``neighborlist_backend`` on the ASE calculator.
* :ref:`TorchSim <torchsim-neighbor-lists>`: pass a ``neighbor_list_fn`` callable.
* :ref:`tace-eval <eval-neighbor-lists>`: use ``--nl_backend`` for raw structures.
* :doc:`../deployment/lammps` and :doc:`../deployment/nvalchemi` build their own lists.

For ASE and ``tace-eval``, ``alchemiops`` uses the current CUDA device when
available, otherwise CPU. The model device does not select the search device.
