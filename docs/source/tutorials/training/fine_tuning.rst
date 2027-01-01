Fine-tuning
===========

Start a new run from a :doc:`foundation model <../foundation>` or local
``.pt`` or ``.ckpt`` file. Use ``tace-finetune`` to prepare a fine-tuning plan
and merge weights after training. **Start training with** ``tace-train``.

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

Start from TACE-OAM-L
---------------------

In :download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`,
set :ref:`your data paths <training-data>` and the starting model:

.. code-block:: yaml

   finetune_from_model: TACE-OAM-L

Without ``finetune_config.yaml``, TACE uses **full fine-tuning**.
For LoRA, run the following commands in the directory containing ``tace.yaml``:

.. code-block:: bash

   # Generate finetune_config.yaml.
   tace-finetune -m TACE-OAM-L --type lora

   # Validate the configuration and show trainable parameters.
   tace-finetune -m TACE-OAM-L

   # Start fine-tuning.
   tace-train -cn tace.yaml

To combine methods, use ``rules`` in ``finetune_config.yaml``. For example:

.. code-block:: yaml

   rules:
     - {target: interaction, type: lora, rank: 4, alpha: 8}
     - {target: product, type: dora, rank: 8, alpha: 16}
     - {target: readout, type: full}

Export the result
-----------------

After training, run this command from ``checkpoints_epoch/`` to merge the
adapters into the model weights:

.. code-block:: bash

   tace-finetune -m last.ckpt --merge -o merged.pt