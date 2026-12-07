Train and evaluate
==================

Start with a `training YAML <https://github.com/xvzemin/tace/tree/main/examples/train>`__
that predicts the quantities in your dataset. Set :doc:`the structure paths,
label names and validation split <data>`. Use a separate run directory for
each experiment so its checkpoints and split files stay together. If you
copy a YAML, update any data paths relative to its new location.

Start a run
-----------

You need two inputs: a YAML and labeled training structures. A separate
validation file is optional when you set ``dataset.valid_ratio``; a test
set is optional and is not used to fit weights. In the directory containing
your YAML, preview the configuration, then train:

.. code-block:: bash

   tace-train -cn tace.yaml --cfg job
   tace-train -cn tace.yaml

To change just the learning rate, for example, append ``optimizer.lr=0.001``
to the second command. To keep that change, put it in a small YAML that
:doc:`inherits the base <details/defaults>`. Use ``null`` for an unset value,
not the string ``"None"``.

The `standard TACE example <https://github.com/xvzemin/tace/blob/main/examples/train/TACE/tace.yaml>`__
produces the following files:

.. list-table::
   :header-rows: 1

   * - Output
     - What to use it for
   * - ``_full_config.yaml``
     - Inspect the configuration used for the run.
   * - ``statistics_0.yaml``
     - Check the dataset statistics and elemental reference energies for fidelity 0.
   * - ``train.index`` and ``valid.index``
     - Recover the zero-based frame IDs when validation is split from the training source.
   * - ``checkpoints_epoch/*.ckpt``
     - Select a checkpoint by its validation metrics. ``last.ckpt`` is the latest, not necessarily the best.
   * - ``lightning_logs/`` (default logger)
     - Follow training and validation loss and errors across epochs.
   * - ``outputs/``
     - Find Hydra's run log and configuration snapshot.

.. tip::

   TACE reuses existing ``statistics_<fidelity>.yaml`` files in the run
   directory. Keep them when resuming the same experiment. For a different
   dataset or reference-energy convention, start in a fresh directory.

.. _resume-training:

Resume or evaluate
------------------

To continue an interrupted run with optimizer and scheduler state, keep its
full training checkpoint and use the original training config and split:

.. code-block:: bash

   tace-train -cn tace.yaml resume_from_model=checkpoints_epoch/last.ckpt

To start a new optimizer from existing weights instead, use :doc:`finetune`.
To evaluate an independent, labeled test set with an eager model:

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt --backend state_dict --device cpu -o model.pt
   tace-eval -m model.pt -i test.extxyz -t 1 --device cpu -o predicted.extxyz

The second command prints the errors and saves predictions. Use ``-t 0``
for prediction without computing metrics. For a complete example with real
validation frames, see :doc:`/start/train`. See :doc:`acceleration` for
compiled training and inference, and :doc:`/reference/configuration` for the
remaining YAML fields.
