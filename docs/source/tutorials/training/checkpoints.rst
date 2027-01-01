Checkpoints and export
======================

.. container:: tace-choices

   Files

   ``.ckpt``
      :ref:`Resume a run <resume-training>` with its optimizer and progress.

   ``.pt``
      Share weights and statistics for inference, :doc:`fine_tuning` or :doc:`conversion`.

   ``.pt2``
      Run :ref:`compiled inference <tace-export-tutorial>` on a compatible device.

.. _validation-and-logging:

Validation and checkpointing
----------------------------

Each validation reports training errors since the start of the epoch and
evaluates the full validation set. TACE runs the test set only after training.

.. tab-set::

   .. tab-item:: Epoch

      By default, ``tace.yaml`` validates and updates ``checkpoints_epoch/last.ckpt``
      after every epoch. To change either interval, edit these fields:

      .. code-block:: yaml

         trainer:
           check_val_every_n_epoch: 1
         callbacks:
           checkpoint_epoch:
             every_n_epochs: 1

   .. tab-item:: Step

      To also validate every 20,000 training batches, edit these fields in
      ``tace.yaml``. Setting ``check_val_every_n_epoch: null`` counts batches
      across epochs. TACE still validates at the end of each complete epoch.

      .. code-block:: yaml

         trainer:
           check_val_every_n_epoch: null
           val_check_interval: 20000
         callbacks:
           checkpoint_epoch:
             save_on_train_epoch_end: true

      To save a checkpoint every 5,000 optimizer steps, uncomment the
      ``callbacks.checkpoint_step`` block and set ``every_n_train_steps: 5000``.
      With gradient accumulation, one optimizer step can span several batches.

      If both validation schedules coincide, TACE validates twice. When both
      checkpoints are due, TACE saves one in ``checkpoints_epoch/`` and one
      in ``checkpoints_step/``.

Export weights
--------------

From the training directory, export the latest epoch checkpoint:

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt --backend state_dict -o model.pt

``last.ckpt`` is not necessarily the best checkpoint on validation.
Keep it if you plan to resume. For LAMMPS, use the
:doc:`LAMMPS exporter <../deployment/lammps>` instead.
