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

For early stopping or checkpoint selection, choose a
:ref:`metric <config-metric>` that validation reports. See
:ref:`checkpoints-and-export` for epoch and step intervals.

.. dropdown:: Example: callbacks

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: callbacks

.. _config-resume:

Resume training
---------------

:ref:`Resume from a full checkpoint <resume-training>` to restore the optimizer,
learning rate, random states, completed batches and accumulated errors.
The new ``max_epochs`` and gradient clipping settings still apply.

For exact sampler recovery keep the dataset, source order, repeats, seed,
shuffle, world size, batch limit and ``drop_last`` unchanged. Use
``limit_train_batches: 1.0`` and ``overfit_batches: 0``.
