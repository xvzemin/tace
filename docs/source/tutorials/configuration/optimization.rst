Optimization
============

In :download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`,
use ``synth_metric`` to select a model and ``optimizer`` and ``scheduler``
to control weight updates. Configure the training objective under :doc:`loss`.

.. _config-metric:

Validation metric
-----------------

TACE reports MAE and RMSE over labeled components across batches and devices.
For forces, ``val/forces_mae`` includes all labeled atoms. The
``val/free_forces_mae`` and ``val/fixed_forces_mae`` metrics cover each group
when present, even if you train on free atoms only.

``synth_metric`` combines validation metrics into ``val/synth_metric`` for
checkpoint selection, early stopping or scheduling. It does not change
the training loss.

.. dropdown:: Example: synth_metric
   :open:

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: synth_metric

.. _config-optimizer:

Optimizer
---------

Set ``optimizer._target_`` to the optimizer class and supply its arguments,
such as ``lr`` and ``weight_decay``. The base configuration uses
`AdamW <https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html>`__.
:download:`examples/train/benchmark/3BPA/o3_muon.yaml <../../../../examples/train/benchmark/3BPA/o3_muon.yaml>`
overrides the optimizer in the :doc:`3BPA configuration <index>` with hybrid Muon.

.. dropdown:: Example: optimizer
   :open:

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: optimizer

.. _config-scheduler:

Learning rate scheduler
-----------------------

Set ``scheduler._target_`` to the schedule and ``extra.interval`` to
``epoch`` or ``step``. For a validation-driven scheduler such as
`ReduceLROnPlateau <https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html>`__,
set ``extra.monitor`` to a logged validation metric.

.. dropdown:: Example: scheduler
   :open:

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: scheduler
