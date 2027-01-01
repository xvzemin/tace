Trainer
=======

Set ``trainer.max_epochs`` and ``trainer.devices`` in ``tace.yaml``.
Use ``devices: auto`` for all visible GPUs. The :ref:`batch size <epoch-sampling>`
is shared across devices. See `Lightning Trainer
<https://lightning.ai/docs/pytorch/stable/common/trainer.html>`__ for other options.

.. dropdown:: Example: trainer

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: trainer

Precision
---------

Set ``dtype``, not ``trainer.precision``. Graph data and geometry stay in float64.

* ``model``: float32 or float64 for network weights.
* ``autocast``: mixed precision for supported operations.
* ``matmul``: IEEE or TF32 for FP32 matrix multiplications.

.. dropdown:: Example: dtype

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: dtype

.. _config-misc:

Experiment settings
-------------------

Use ``misc`` for the experiment name, seeds and
:doc:`environment variables <../reference/environment_variables>`.

.. dropdown:: Example: misc

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: misc

.. _config-logger:

Logger
------

Set ``logger._target_`` to a `Lightning logger <https://lightning.ai/docs/pytorch/stable/extensions/logging.html>`__
such as ``lightning.pytorch.loggers.CSVLogger``. Use a list for multiple loggers.

.. dropdown:: TensorBoard and Weights & Biases

   Install TensorBoard and :ref:`Weights & Biases <install-tracking>`.
   In offline mode W&B stores the run locally. Use ``trainer/global_step``
   as its step axis.

   .. code-block:: yaml

      logger:
        - _target_: lightning.pytorch.loggers.TensorBoardLogger
          save_dir: logs
          name: tace
        - _target_: lightning.pytorch.loggers.WandbLogger
          project: tace
          save_dir: logs
          log_model: false

.. _config-callbacks:

Callbacks
---------

The example saves ``checkpoints_epoch/last.ckpt`` every epoch. If you monitor
a score, choose a :ref:`metric <config-metric>` that validation reports.

.. dropdown:: Example: callbacks

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: callbacks

Validation and logging
----------------------

Each epoch ends with cumulative training errors and a full validation pass
if configured. Test runs only after training. Intermediate validation also
evaluates the entire validation split and reports training errors since the
start of the epoch.

.. dropdown:: Validate every 20,000 batches and save every 5,000 updates

   .. code-block:: yaml

      trainer:
        check_val_every_n_epoch: null
        val_check_interval: 20000
      callbacks:
        checkpoint_epoch:
          _target_: lightning.pytorch.callbacks.ModelCheckpoint
          dirpath: checkpoints_epoch
          every_n_epochs: 1
          save_on_train_epoch_end: true
          save_top_k: -1
          save_weights_only: false
        checkpoint_step:
          _target_: lightning.pytorch.callbacks.ModelCheckpoint
          dirpath: checkpoints_step
          every_n_train_steps: 5000
          save_on_train_epoch_end: false
          save_top_k: -1
          save_weights_only: false

   The step interval spans epoch boundaries. An intermediate validation reports
   cumulative training errors and evaluates the entire validation split. Step
   and epoch schedules are independent. A step that coincides with an epoch
   boundary triggers two validations and, when both saves are due, two
   checkpoints in separate directories.

   With one optimizer update per batch, the first step checkpoint follows batch
   index 4,999 and the first step validation follows batch index 19,999.
   With gradient accumulation, the validation interval counts batches while
   ``every_n_train_steps`` counts optimizer updates.

.. _config-resume:

Resume training
---------------

:ref:`Resume from a full checkpoint <resume-training>` to restore the optimizer,
learning rate, random states, completed batches and accumulated errors.
The new ``max_epochs`` and gradient clipping settings still apply.

For exact sampler recovery keep the dataset, source order, repeats, seed,
shuffle, world size, batch limit and ``drop_last`` unchanged. Use
``limit_train_batches: 1.0`` and ``overfit_batches: 0``.
