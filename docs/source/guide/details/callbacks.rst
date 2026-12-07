callbacks
=========

Each entry names a `Lightning callback <https://lightning.ai/docs/pytorch/stable/extensions/callbacks.html>`__.
The example writes the last checkpoint to ``checkpoints_epoch/last.ckpt``.
Set the monitored metric to one produced by your validation configuration.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: callbacks
