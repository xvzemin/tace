Fine-tuning
===========

Start a new run from a :doc:`foundation model <../foundation>` or local
``.pt`` or ``.ckpt`` file. To keep the optimizer and training progress,
:ref:`resume the run <resume-training>` instead.

Start from TACE-OAM-L
---------------------

Copy :download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`,
set :ref:`your data paths <training-data>` and edit these fields:

.. code-block:: yaml

   finetune_from_model: TACE-OAM-L
   finetune: null
   resume_from_model: null

.. code-block:: bash

   tace-train -cn tace.yaml

TACE loads the architecture and statistics from the starting model.
Check that it covers your elements.

.. _fine-tuning-options:

Choose what to update
---------------------

.. container:: tace-choices

   Update

   FullFT
      ``full`` updates the original weights.

   FreezeFT
      ``freeze`` keeps the selected parameters fixed.

   `LoRAFT <https://arxiv.org/abs/2106.09685>`__
      ``lora`` learns a low-rank correction to each selected matrix.

   `DoRAFT <https://proceedings.mlr.press/v235/liu24bn.html>`__
      ``dora`` adapts the direction and learns a magnitude per output channel.

Set ``finetune: {type: full}`` to update all weights.
With a starting model, ``finetune: null`` uses this mixed plan:

.. code-block:: yaml

   finetune:
     rules:
       - {target: interaction, type: lora, rank: 4, alpha: 8}
       - {target: product, type: dora, rank: 8, alpha: 16}
       - {target: readout, type: full}

Unselected parameters stay frozen. Freeze rules take precedence. For example,
add ``- {target: interaction, type: freeze, layers: [0]}`` to fix the first layer.

Export the result
-----------------

Merge adapters into the weights for deployment:

.. code-block:: bash

   tace-finetune -m checkpoints_epoch/last.ckpt --merge -o merged.pt

Keep the original checkpoint to :ref:`resume training <resume-training>`.
