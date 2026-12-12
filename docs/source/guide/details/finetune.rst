Fine-tuning options
===================

``finetune_from_model`` accepts a registered name or an eager model path.
With no source, training starts from scratch. Do not combine it with
:doc:`resume_from_model <resume>`. Use ``tace-train`` for fine-tuning.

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
   ``node_update``, ``product``, ``readout``, or a module path pattern relative
   to the model inside ``readout_fn``, such as
   ``representation.interactions.*.linear_down``. Defaults to ``"*"`` for
   the entire model.
``layers``
   Zero-based layer indices for Interaction, Product, EdgeUpdate or
   NodeUpdate. Defaults to all layers.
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
trainable parameters are errors. See :doc:`the tutorial <../finetune>`.
