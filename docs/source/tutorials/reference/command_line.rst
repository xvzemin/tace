Command-line reference
======================

Use ``COMMAND --help`` for options. To train with
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`,
run ``tace-train -cn tace.yaml`` from the directory containing the file.

.. dropdown:: All commands

   .. list-table::
      :header-rows: 1
      :widths: 28 72

      * - Command
        - Purpose
      * - ``tace-dataset``
        - :ref:`Preview or download published datasets <published-datasets>`
      * - ``tace-train``
        - Train, resume or fine-tune with :ref:`automatic execution planning <execution-plans>`
      * - ``tace-eval``
        - Predict from structures or cached graph shards
      * - ``tace-export-train``
        - Export an editable model for training or transfer
      * - ``tace-export-eval``
        - Export state-dict, full-model, or AOTI inference artifacts
      * - ``tace-export-lammps``
        - Export a LAMMPS ML-IAP loader
      * - ``tace-compile``
        - Alias for ``tace-export-eval``
      * - ``tace-split``
        - Split an ASE-readable dataset into train/validation/test files
      * - ``tace-finetune``
        - Inspect trainable parameters, generate a method template or merge adapters
      * - ``tace-export-elements``
        - Export a model with the requested element vocabulary
      * - ``tace-convert-cgtp``
        - Replace supported CGTP convolution implementations (not a model basis conversion)
      * - ``tace-update``
        - Update model statistics such as atomic energies, scale, and shift
      * - ``tace-average``
        - Average parameters from models with identical architectures
      * - ``tace-plot-diatom``
        - Plot energy and force curves for every homonuclear pair in a model
      * - ``tace-clean``
        - Remove standard training outputs from the current directory

Evaluate a dataset
------------------

.. code-block:: bash

   tace-eval -m TACE-OAM-L -i structures.xyz -o predictions.xyz

By default, ``tace-eval`` distributes independent structures across visible
CUDA GPUs, or uses the CPU when none are available. ``-b`` or ``--global_batch``
sets the total batch size across devices. Predictions retain input order and
``--test 1`` combines errors over all valid labels. To select one device,
pass ``--device cuda:0`` or ``--device cpu``. A single structure stays on
one device; see :ref:`lammps-multiple-gpus` for domain decomposition.

.. _eval-neighbor-lists:

Evaluation neighbor lists
~~~~~~~~~~~~~~~~~~~~~~~~~

For raw structures, ``--nl_backend`` selects a :doc:`neighbor_list` backend.
TACE builds neighbors one batch at a time. To reuse a cached neighbor
list, pass a graph directory or a quoted pattern such as
``-i 'graphCache/test_shard*.lmdb'``. Use the same cutoff as the model.
If the directory also contains raw structures, select the shards explicitly
to avoid rebuilding the graphs.

Diatomic energy and force curves
--------------------------------

.. code-block:: bash

   tace-plot-diatom -m TACE-OAM-L

The command writes one PNG per element in the model. For example:

.. figure:: /figures/diatom_Si-Si.png
   :alt: Predicted energy and radial force of a silicon dimer versus separation.
   :width: 95%

   ``diatom_Si-Si.png`` — total energy (eV) and force on the second Si atom
   along the bond (eV/Å). These are TACE-OAM-L predictions, not DFT labels.

Other common commands
---------------------

.. code-block:: bash

   tace-split -i dataset.xyz -n 800 100 100 -s 42
   tace-export-elements -m TACE-OAM-L -e H C O -o HCO.pt
   tace-average -m epoch-90.ckpt epoch-95.ckpt epoch-100.ckpt -e 0

.. warning::

   ``tace-clean`` removes generated outputs **including checkpoints**
   from the current run directory. Only run it if you intend to discard them.
