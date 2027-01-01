Dataset
=======

.. container:: tace-flow

   * **Raw structures**

     Split the files and build or reuse graphs. Compute statistics, then filter.

     ``repeats`` per retained structure

   * **Isolated atoms**

     Use each head's reference energies to generate atoms. No filtering.

     ``repeats`` per element

   * **Diatoms**

     Read labeled pairs from a separate file. No filtering.

     ``diatoms_repeats`` per pair

   #. **Epoch sampling** Apply the specified repeats, then shuffle if enabled.
   #. **Global batch** Group by structure count or atom budget.
   #. **Load balancing** Distribute graphs by atom and edge counts.
   #. **Augmentation** Apply optional transforms before batching on each device.
   #. **Training step** Predict, compute the loss and backpropagate. Update the
      weights after any gradient accumulation.

This page uses the single-head configuration in
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`.
For multiple heads and registered datasets, see :doc:`../training/large_scale`.

.. _training-data:

Use your own structures
-----------------------

In the :ref:`training example <first-fit>`, set ``dataset.sources.default.train``
to your extended XYZ file or ASE database. Keep ``valid_ratio`` to hold out
part of the training set, or replace it with ``valid`` for a separate file.

By default, TACE looks up each :doc:`property <../reference/properties>` by
its own name. Use ``dataset.keys`` to override a field name or set it to
``null`` to skip that label. Missing labels have zero weight.

.. code-block:: yaml

   dataset:
     keys: {}  # TACE property: field in the input file
     #   energy: energy
     #   forces: forces
     #   stress: stress
     #   virials: virials
     #   ...
     sources:
       default:
         # Each split accepts a file, a directory or a flat list of paths.
         train: train.extxyz
         valid: valid.extxyz

Run ``tace-train -cn tace.yaml`` from the directory containing the YAML file.

.. dropdown:: File formats and split selection

   ``reader: auto`` recognizes ASE files, SQLite and ASE-LMDB. You can also
   select ``ase``, ``ase_db`` or ``aselmdb`` explicitly. TACE searches directories
   recursively and reads tar, compressed tar and ZIP files in archive order.
   Use ``data.tar.gz/train`` to select a directory inside an archive.

   Choose at most one validation method per source:

   * ``valid``: separate files. Remove an inherited ``valid_ratio`` or set it to ``null``.
   * ``valid_ratio``: hold out a fraction using ``dataset.split_seed`` before filtering.
   * ``valid_index``: distinct zero-based indices, one per line. The rest go to
     training unless you supply a disjoint ``train_index``.

   Without validation, choose a scheduler that does not require validation
   metrics. ``train_limit`` applies before splitting. ``valid_limit``,
   ``test_limit`` and ``diatoms_limit`` keep the first N records of each input.

.. _training-graph-cache:
.. _graph-storage:

Reuse graphs
------------

.. container:: tace-choices

   Graphs

   ``memory``
      Build once in RAM for small datasets.

   ``lmdb``
      Reuse compressed graphs across runs.

   ``on_the_fly``
      Rebuild neighbors for each batch.

For larger datasets, cache graphs on a local SSD:

.. code-block:: yaml

   dataset:
     storage_mode: lmdb
     shard_dirs: [/ssd/graphCache]

TACE builds graphs once and reuses them on later runs. Each source can
override ``shard_dirs``.

.. dropdown:: Read existing graphs

   Set ``reader: graph`` and point each split to its graph directories.

   .. code-block:: yaml

      dataset:
        storage_mode: lmdb
        sources:
          bulk:
            reader: graph
            train: [/ssd/train-a, /ssd/train-b]
            valid: /ssd/valid

Statistics and references
-------------------------

TACE computes ``statistics.yaml`` from the original training split before
filtering, repetition or augmentation.

Training filters
----------------

Set ``dataset.filter.enabled: true`` to filter training structures in memory
or on disk. Filters do not change the cache, statistics, validation or test
sets. For example, limit the number of directed edges per structure:

.. code-block:: yaml

   dataset:
     filter:
       enabled: true
       max_edges: 24000

The example also checks connectivity and force consistency. See the
``filter`` comments in ``tace.yaml`` for individual limits.

.. _training-augmentation:

Training augmentation
---------------------

Under ``dataset.augmentation``, list the fields to transform together.
Each structure gets its own random transformation when read for training.
The cache, epoch size and evaluation data stay unchanged.

.. tab-set::

   .. tab-item:: Spatial rotation

      .. code-block:: yaml

         dataset:
           augmentation:
             rotate_vectors: [positions, forces]
             rotate_matrices: [stress]

      Rotate vectors as :math:`R\mathbf{v}` and matrices as :math:`R A R^\top`.
      Rotating ``positions`` also rotates the lattice. Include all labels
      that change with the frame, such as ``forces``, ``stress`` or ``hessian``.

   .. tab-item:: Spin transformations

      .. code-block:: yaml

         dataset:
           augmentation:
             rotate_vectors: [initial_noncollinear_magmoms, noncollinear_magnetic_forces]
             flip_sign: [initial_noncollinear_magmoms, noncollinear_magnetic_forces]

      In the :doc:`CrN example <../extensions/mtace>`, the spins rotate
      independently of the lattice. Use this rotation only without spin-orbit
      coupling. ``flip_sign`` reverses all listed fields together with 50% probability.

.. _epoch-sampling:

Epoch sampling
--------------

Without gradient accumulation, each optimizer step uses one global batch
across all GPUs. Choose how to size the batch:

.. tab-set::

   .. tab-item:: By structure count

      Set ``global_batch`` to use 512 structures per full batch, regardless
      of the number of GPUs.

      .. code-block:: yaml

         dataset:
           train_dataloader:
             global_batch: 512

   .. tab-item:: By atom count

      Set ``global_max_atoms`` to limit each batch to 52,000 atoms.
      The number of structures varies with their sizes.

      .. code-block:: yaml

         dataset:
           train_dataloader:
             global_batch: null
             global_max_atoms: 52000

In both modes, TACE balances the workload across GPUs using atom and edge
counts. GPUs may receive different numbers of structures to reduce idle
time and peak memory use.

.. dropdown:: Independent repeats for structures, isolated atoms and diatoms

   .. code-block:: yaml

      dataset:
        isolated_atoms:
          PBE: {repeats: 4}
        sources:
          default:
            train: train.extxyz
            repeats: 2
            diatoms: pairs.extxyz
            diatoms_repeats: 3

   Each epoch draws every retained training structure twice, each isolated
   element four times and each pair three times.

.. dropdown:: Extra structures per batch

   Use ``extra_global_batch`` on a separate source for rare or expensive
   labels such as Hessians.

   .. code-block:: yaml

      dataset:
        train_dataloader:
          global_batch: 512
        sources:
          default:
            train: train.extxyz
          phonons:
            train: phonons.extxyz
            extra_global_batch: 6

   Across all GPUs, TACE processes 512 regular structures and 6 from
   ``phonons`` in two passes. Both contribute to one update, with each loss
   normalized as if all 518 structures were processed together.
   The extra source cycles without changing the epoch length. Use a fixed
   ``global_batch`` and omit ``repeats`` and ``diatoms`` on the extra source.

.. dropdown:: Dataset settings in the training example
   :open:

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: dataset
