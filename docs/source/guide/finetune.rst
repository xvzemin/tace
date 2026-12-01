Fine-tune a model
=================

Fine-tuning starts a new training run from the weights of :doc:`a released
model <foundation>` or a local eager model. To continue the same optimization
run, use :doc:`resume_from_model <details/resume>` with a full checkpoint instead.

Full fine-tuning
----------------

In a fresh directory, prepare your training YAML for :doc:`the new dataset
<data>`. Make sure its elements and labels are supported by the starting
model. With no ``finetune`` mapping or ``finetune_config.yaml``, run:

.. code-block:: bash

   tace-train -cn tace.yaml finetune_from_model=TACE-OAM-7M

This uses the starting model's architecture and statistics. The new run
writes its own ``checkpoints_epoch/last.ckpt``.

Freeze parameters or train low-rank adapters
--------------------------------------------

From the same run directory, generate a template for the **same starting
model**:

.. code-block:: bash

   tace-finetune -m TACE-OAM-7M

Edit ``finetune_config.yaml`` before launching training. It contains two
independent sections:

* ``freeze`` lists parameter names from this model. ``true`` freezes that
  parameter; set entries to ``false`` for parameters you want to fit. For
  freeze-only training, remove the ``lora`` mapping and unfreeze at least
  one parameter.
* ``lora`` selects layer types for `LoRA <https://arxiv.org/abs/2106.09685>`__.
  For example, ``torchLinear: {r: 4, alpha: 8}`` requests rank 4 for that
  type. Remove types you do not want to adapt.

Run the full fine-tuning command above. Check the log for the loaded
fine-tuning config and, when using LoRA, the number of layers with adapters.
To merge the trained adapters for inference:

.. code-block:: bash

   tace-convert-lora -m checkpoints_epoch/last.ckpt --type merge_lora

This writes ``checkpoints_epoch/last.ckpt-merged_lora.pt``. Keep the
unmerged checkpoint to continue training.

Different elements or reference energies
----------------------------------------

To keep only H, C and O, use
``tace-export-elements -m TACE-OAM-7M -e H C O -o HCO.pt``. To change
elemental reference energies, set ``atomic_energy`` in
``statistics_0.yaml`` (or the corresponding fidelity file) and run
``tace-update -m HCO.pt -u atomic_energy`` from that directory. Use the
resulting ``new_statistics.pt`` as your ``finetune_from_model``. See
:doc:`scripts` for the other update options.
