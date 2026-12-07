logger
======

Select a `Lightning logger <https://lightning.ai/docs/pytorch/stable/extensions/logging.html>`__
with ``logger._target_``, for example
``lightning.pytorch.loggers.CSVLogger``. For
`Weights & Biases <https://docs.wandb.ai/>`__, select its logger and set
``misc.env.WANDB_MODE`` to ``offline`` or ``online``.

.. literalinclude:: ../../../../examples/train/TACE/tace.yaml
   :language: yaml
   :start-at: # # You can specify the logger here
   :end-before: trainer:
