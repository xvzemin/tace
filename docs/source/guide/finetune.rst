Fine-tune a model
=================

Start in a new run directory with the :download:`TACE training YAML
<../../../examples/train/TACE/tace.yaml>`. Set ``dataset.train_file`` to your
structures and check the element vocabulary, reference energies and
:ref:`label keys <training-data>` against the :doc:`starting model <foundation>`.

Inspect the default plan
------------------------

.. code-block:: bash

   tace-finetune -m TACE-OAM-7M
   tace-train -cn tace.yaml finetune_from_model=TACE-OAM-7M

The first command prints the selected methods and trainable parameter
counts without writing a file. The second starts a new optimizer using
the pretrained architecture and statistics. With ``finetune: null``, the
default is `LoRAFT <https://arxiv.org/abs/2106.09685>`__ in Interaction,
`DoRAFT <https://proceedings.mlr.press/v235/liu24bn.html>`__ in Product
and FullFT in Readout. All other parameters are frozen.

Choose a method
---------------

Set ``finetune: {type: full}`` in the training YAML to update all trainable
parameters. To edit a separate LoRAFT template instead, run:

.. code-block:: bash

   tace-finetune -m TACE-OAM-7M --type lora
   tace-finetune -m TACE-OAM-7M --config finetune_config.yaml --dry-run
   tace-train -cn tace.yaml finetune_from_model=TACE-OAM-7M finetune=finetune_config.yaml

The template contains the contents of ``finetune``, without an outer key.
Training only reads a separate file when its path is specified.

Mix methods and freeze parameters
---------------------------------

For example, edit ``finetune_config.yaml`` to keep the first Interaction
fixed and freeze the Product magnitudes while learning the directions:

.. code-block:: yaml

   rules:
     - {target: interaction, type: lora, rank: 4, alpha: 8}
     - {target: product, type: dora, rank: 8, alpha: 16}
     - {target: readout, type: full}
     - {target: interaction, type: freeze, layers: [0]}
     - {target: product, type: freeze, parameters: ["*.magnitude"]}

Preview the file and verify that ``representation.interactions.0`` shows
zero trainable parameters. See :ref:`fine-tuning-options`
for targets and sharing.

Resume or merge
---------------

Check the validation errors in the training log. To :ref:`resume <config-resume>`
the same optimization, use the original checkpoint and leave both
``finetune_from_model`` and ``finetune`` unset. To export ordinary model
weights instead, run:

.. code-block:: bash

   tace-finetune -m checkpoints_epoch/last.ckpt --merge -o merged.pt
   tace-eval -m merged.pt -i structures.xyz --device cpu

Use the merged model for deployment. Keep the original checkpoint for
optimizer state, EMA and adapter parameters.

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

.. _fine-tuning-options:

Fine-tuning options
-------------------

``finetune_from_model`` accepts a registered name or an eager model path.
With no source, training starts from scratch. Do not combine it with
:ref:`resume_from_model <config-resume>`. Use ``tace-train`` for fine-tuning.

``finetune`` accepts a mapping or a YAML file containing that mapping.
With a source model, ``null`` selects the following rules:

.. code-block:: yaml

   finetune:
     rules:
       - {target: interaction, type: lora, rank: 4, alpha: 8}
       - {target: product, type: dora, rank: 8, alpha: 16}
       - {target: readout, type: full}

Use a single mapping such as ``finetune: {type: full}`` for one rule.
For example, ``finetune: {type: freeze, target: interaction, layers: [0]}``
fixes the first Interaction and updates the remaining trainable parameters.
Rules accept the following fields:

``type``
   ``full`` (FullFT) updates original parameters. ``lora`` (LoRAFT) and
   ``dora`` (DoRAFT) adapt channel matrices, leaving base weights, biases
   and channelwise coefficients frozen. DoRAFT also learns an independent
   magnitude per output channel. ``freeze`` (FreezeFT) excludes parameters
   from updates. Used alone, FreezeFT updates the remaining original
   parameters. In mixed plans, unselected parameters stay frozen.
``target``
   ``node_embedding``, ``edge_embedding``, ``edge_update``, ``interaction``,
   ``product``, ``readout``, or a module path pattern relative
   to the model inside ``readout_fn``, such as
   ``representation.interactions.*.linear_down``. Defaults to ``"*"`` for
   the entire model.
``layers``
   Zero-based layer indices for Interaction, Product or EdgeUpdate.
   Defaults to all layers.
``rank``, ``alpha``
   Positive low-rank dimension (default 4) and numerator of the update
   scale ``alpha / rank`` (default ``alpha = rank``).
``element_aware``, ``expert_aware``
   Give each element or expert independent low-rank factors. Defaults
   are ``false`` and ``true``. DoRAFT magnitudes keep both axes.
``parameters``
   FreezeFT only. List of parameter name patterns relative to the target,
   e.g. ``["*.bias"]`` or ``["*.ft_adapters.*.magnitude"]``. Defaults to
   all parameters in the target. Freezing a base matrix disables its
   adapter. For the global target, names include ``readout_fn.``.

FreezeFT takes precedence regardless of rule order. Overlapping update
methods, unknown targets, unmatched freeze patterns and plans with no
trainable parameters are errors.
