Trainer
=======

For a complete list of parameters, see the `Lightning Trainer documentation
<https://lightning.ai/docs/pytorch/stable/common/trainer.html>`_.

Set ``trainer.max_epochs`` and ``trainer.devices`` for the current run.
Choose network precision with ``dtype``, not ``trainer.precision``.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: trainer

Precision (dtype)
-----------------

Set ``dtype.model`` to ``float32`` or ``float64``. Graph data and geometry
remain float64. ``dtype.autocast`` selects mixed precision for supported
network operations; ``dtype.matmul`` selects IEEE or TF32 FP32 matrix
multiplication. Do not set ``trainer.precision`` independently.
See :doc:`/guide/environment_variables` for environment overrides.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: dtype

.. _config-misc:

Experiment settings
-------------------

The misc section configures experiment metadata, logging, reproducibility,
environment variables, and optional training controls. See
:doc:`../environment_variables` for TACE switches and :doc:`../training`
for multi-GPU training.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: misc

.. _config-logger:

Logger
------

Select a `Lightning logger <https://lightning.ai/docs/pytorch/stable/extensions/logging.html>`__
with ``logger._target_``, for example
``lightning.pytorch.loggers.CSVLogger`` or the
`Weights & Biases <https://docs.wandb.ai/>`__ logger:

.. literalinclude:: ../../../../examples/train/TACE/tace.yaml
   :language: yaml
   :start-at: # logger:
   :end-before: trainer:

To record the same metrics in TensorBoard and W&B, install ``tensorboard`` and
``wandb`` and configure a list of loggers:

.. code-block:: yaml

   logger:
     - _target_: lightning.pytorch.loggers.TensorBoardLogger
       save_dir: logs
       name: tace
     - _target_: lightning.pytorch.loggers.WandbLogger
       project: tace
       save_dir: logs
       log_model: false

TensorBoard reads local event files. In offline mode W&B writes a local run
without sending data to the server. Use ``trainer/global_step`` as its step axis.

.. _config-callbacks:

Callbacks
---------

Each entry names a `Lightning callback <https://lightning.ai/docs/pytorch/stable/extensions/callbacks.html>`__.
The example writes the last checkpoint to ``checkpoints_epoch/last.ckpt``.
Set the monitored metric to one produced by your validation configuration.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: callbacks

.. _config-resume:

Resuming a run
--------------

Set ``resume_from_model`` to a full training checkpoint, or ``null`` to start
without resuming:

.. code-block:: yaml

   resume_from_model: /path/to/model.ckpt

The checkpoint restores optimizer state, including its learning rate. Trainer
settings such as ``max_epochs`` and gradient clipping use the current
configuration. For sampler recovery requirements, see :doc:`dataset`.

Validation and logging
----------------------

Training metrics accumulate from the start of each epoch. Each epoch ends
with a full training summary and, when configured, a validation pass. Test
runs only after fitting if a test split exists. Sanity checks do not produce
training or validation summaries.

To evaluate every 20,000 training batches and save every 5,000 optimizer
updates in addition to the epoch schedule, configure separate callbacks:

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
