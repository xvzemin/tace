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
:doc:`../environment_variables` for the variables accepted through ``misc.env``
and the settings that must be supplied before Python starts.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: misc

.. _config-logger:

Logger
------

Select a `Lightning logger <https://lightning.ai/docs/pytorch/stable/extensions/logging.html>`__
with ``logger._target_``, for example
``lightning.pytorch.loggers.CSVLogger``. For
`Weights & Biases <https://docs.wandb.ai/>`__, select its logger and set
``misc.env.WANDB_MODE`` to ``offline`` or ``online``.

.. literalinclude:: ../../../../examples/train/TACE/tace.yaml
   :language: yaml
   :start-at: # # You can specify the logger here
   :end-before: trainer:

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

The initial validation sanity check covers only a few batches, so its metrics
can differ from a completed validation epoch.
