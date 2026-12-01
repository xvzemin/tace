.. _checkpoint-tutorial:

Model files and export
======================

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

Keep the original ``.ckpt`` to resume training. Select device and precision
before compiling. A CUDA ``.pt2`` cannot run on CPU; rebuild the package for
a different target. :doc:`ase` and :doc:`torchSim` accept ``.pt2`` directly;
:doc:`lammps` needs a separate ML-IAP loader. The ``full_model`` export
serializes a Python object and depends on its original runtime; prefer
``state_dict`` for an editable copy.
