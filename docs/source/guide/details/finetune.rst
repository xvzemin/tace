finetune_from_model
===================

Set this to a registered foundation-model name or an eager model path to
initialize a new run; ``null`` disables fine-tuning. The optimizer is new.
Use :doc:`resume` for an interrupted run. The optional ``finetune`` mapping
or a generated ``finetune_config.yaml`` configures freezing and LoRA;
see :doc:`../finetune`.
