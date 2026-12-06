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

For a small dataset, freezing most weights or fitting adapters limits how
much the pretrained model can change. Replay of pretraining data is not
automatic. From the same run directory, generate the template for the
**same starting model**:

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

The rank ``r`` sets the number of adapter channels; ``alpha`` scales their
update. A starting range is ``r = 4–32`` and ``alpha`` between ``r`` and
``2r``. Choose using held-out errors.

Run the full fine-tuning command above. Check the log for the loaded
fine-tuning config and, when using LoRA, the number of layers with adapters.
To merge the trained adapters for inference:

.. code-block:: bash

   tace-convert-lora -m checkpoints_epoch/last.ckpt --type merge_lora

This writes ``checkpoints_epoch/last.ckpt-merged_lora.pt``. Keep the
unmerged checkpoint to continue training.

Different elements or reference energies
----------------------------------------

For a dataset containing H, C and O, first keep just those elements:

.. code-block:: bash

   tace-export-elements -m TACE-OAM-7M -e H C O -o HCO.pt

To change the elemental energy baseline as well, put the new H, C and O
reference energies in the ``atomic_energy`` mapping in ``statistics_0.yaml``.
Use the same convention as your new labels. From that directory run:

.. code-block:: bash

   tace-update -m HCO.pt -u atomic_energy

Use the resulting ``new_statistics.pt`` as ``finetune_from_model``, or
``HCO.pt`` if you kept the original references. For multiple fidelities,
use the corresponding ``statistics_<fidelity>.yaml``. See :doc:`scripts`
for the other update options.
