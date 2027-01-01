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

Export weights
--------------

From the training directory, export the latest checkpoint:

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt --backend state_dict -o model.pt

``last.ckpt`` is the most recent checkpoint, not necessarily the best on
validation. Keep it if you plan to resume. For LAMMPS, use the
:doc:`LAMMPS exporter <../deployment/lammps>` instead.
