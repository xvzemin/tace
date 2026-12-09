model
=====

Set architecture fields under ``model.config``. See :doc:`/model/model` for
the meaning of each building block, and :doc:`/guide/conversion` to convert
a trained model.

``resnet.merge_type`` selects how each update joins its projected shortcut:
``null`` and ``add`` use ordinary addition; ``scaled_add`` multiplies the update
by :math:`1/\sqrt{N}`, where :math:`N` counts active residual additions across
the representation. A BAB layer contributes two additions, and BB or AB one;
layers without residual connections do not contribute.

``layerscale`` learns one coefficient per irrep/channel, shared across its
components and initialized to 0.1. ``rezero`` learns one scalar per addition,
initialized to zero. These coefficients use Adam without weight decay when
HybridMuon is selected. All four methods keep the shortcut coefficient at one
and work independently of feature normalization.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: model
