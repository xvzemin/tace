.. _checkpoint-tutorial:

Model files and export
======================

Training writes a **checkpoint**. Export an **eager model** to share weights;
compile that model only when you need a **target-specific inference package**.

.. list-table::
   :header-rows: 1

   * - File
     - Use it for
     - Training state
   * - ``.ckpt``
     - Resume the original Lightning run or load for evaluation
     - Includes optimizer, scheduler and training progress
   * - State-dictionary ``.pt``
     - Eager inference, fine-tuning or :doc:`basis conversion <conversion>`
     - Model configuration, parameters and statistics, not optimizer state
   * - AOTInductor ``.pt2``
     - Compiled inference on a compatible deployment platform
     - Inference only

Export from an existing checkpoint:

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt --backend state_dict -o model.pt
   tace-export-eval -m model.pt --backend aoti --device cuda -o model.pt2

Keep the original ``.ckpt`` to resume training, and keep ``model.pt`` to
re-export later. Its config and modules must still be supported by the
receiving TACE version. Check the :ref:`AOTI requirements <install-aoti>` before export.
Select device and precision before compiling; the OS, PyTorch/CUDA ABI and
GPU architecture must be compatible with the deployment target. A CUDA
``.pt2`` cannot run on CPU. Python, :doc:`ase`, :doc:`torchSim` and :doc:`nvalchemi`
accept the :ref:`same .pt2 package <tace-export-tutorial>` directly;
:doc:`lammps` needs a separate ML-IAP loader. The ``full_model`` export
serializes a Python object and depends on its original runtime; prefer
``state_dict`` for an editable copy.

For transfer learning, ``tace-export-train -m checkpoints_epoch/last.ckpt
-o transfer.pt`` writes editable weights without the previous optimizer.
Use ``finetune_from_model=transfer.pt`` in :doc:`the new run <finetune>`.
