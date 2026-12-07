scheduler
=========

Set ``scheduler._target_`` to the schedule and ``extra.interval`` to
``epoch`` or ``step``. For a validation-driven scheduler such as
`ReduceLROnPlateau <https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html>`__,
set ``extra.monitor`` to a logged validation metric. The YAML below also shows
step-based options.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: scheduler
