Model
=====

Set architecture fields under ``model.config``. See :doc:`/model/model` for
the meaning of each building block, and :doc:`/guide/conversion` to convert
a trained model.

See :doc:`/model/normalization` for ``resnet.merge_type``, feature
normalization and the placement of the residual connections.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: model
