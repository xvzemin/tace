Trainer
=======

Set ``trainer.max_epochs`` and ``trainer.devices`` in
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`.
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

Track ``train/loss_step``, ``train/loss_epoch`` and ``val/loss`` alongside
the :ref:`validation metrics <config-metric>`.

.. tab-set::

   .. tab-item:: Lightning

      Omit ``logger``. Lightning writes logs to ``lightning_logs/`` using
      TensorBoard if available, or CSV otherwise. No extra installation is required.

   .. tab-item:: W&B

      Install :ref:`Weights & Biases <install-tracking>`. The example uses
      ``WANDB_MODE: offline`` to keep runs local.

      .. code-block:: yaml

         logger:
           _target_: lightning.pytorch.loggers.WandbLogger
           project: ${misc.project_name}
           save_dir: wandb_logs
           log_model: false

   .. tab-item:: TensorBoard

      Install :ref:`TensorBoard <install-tensorboard>` and choose a log directory:

      .. code-block:: yaml

         logger:
           _target_: lightning.pytorch.loggers.TensorBoardLogger
           save_dir: tb_logs
           name: ${misc.project_name}

      .. code-block:: bash

         tensorboard --logdir tb_logs

.. _config-callbacks:

Callbacks
---------

For early stopping or checkpoint selection, choose a
:ref:`metric <config-metric>` that validation reports. See
:ref:`checkpoints-and-export` for epoch and step intervals.

.. dropdown:: Example: callbacks

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: callbacks

.. _config-resume:

Resume training
---------------

:ref:`Resume from a full checkpoint <resume-training>` to restore training
and sampler state.
