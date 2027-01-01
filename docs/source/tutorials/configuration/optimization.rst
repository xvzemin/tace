Optimization
============

.. _config-metric:

Validation metric
-----------------

The validation metric controls learning rate scheduling and early stopping.

Start from :download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`
and choose one of the following configurations.

.. tab-set::

   .. tab-item:: Single metric

      Choose the validation loss or any reported MAE or RMSE.

      .. code-block:: yaml

         synth_metric:
           monitor_metric_name: val_loss 
           # Alternatives: val/energy_mae, val/energy_per_atom_mae,
           # val/energy_per_atom_rmse, val/forces_rmse, val/stress_mae

   .. tab-item:: Synthetic metric

      Combine multiple metrics into ``val/synth_metric``. This example weights
      the MAEs and RMSEs for energy, forces and stress.

      .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
         :path: synth_metric

.. _config-optimizer:

Optimizer
---------

Set ``optimizer._target_`` to the optimizer class and supply its arguments,
such as ``lr`` and ``weight_decay``.

.. dropdown:: Example: optimizer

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

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: scheduler
