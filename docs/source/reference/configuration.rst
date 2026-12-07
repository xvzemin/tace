Training YAML
=============

The `base training configuration <https://github.com/xvzemin/tace/blob/main/examples/train/TACE/tace.yaml>`__
is the starting point for all examples. To inspect a composed configuration
without starting training, run ``tace-train -cn tace.yaml --cfg job``.

Where to make a change:

* **Inputs and targets:** :doc:`/guide/details/dataset` sets files, splits,
  keys and batch sizes. :doc:`/guide/details/loss` defines what is fitted;
  :doc:`/guide/details/metric` defines the combined validation score.
* **Model and optimization:** :doc:`/guide/details/model` selects the
  architecture. Set learning rate and decay in :doc:`/guide/details/optimizer`,
  and their schedule in :doc:`/guide/details/scheduler`.
* **Run and outputs:** :doc:`/guide/details/trainer` sets devices and epochs.
  :doc:`/guide/details/callbacks` controls checkpointing; :doc:`/guide/details/logger`
  controls metric logging. Use :doc:`/guide/details/defaults` to inherit
  any of these settings.

.. toctree::
   :maxdepth: 1

   /guide/details/defaults
   /guide/details/dataset
   /guide/details/model
   /guide/details/loss
   /guide/details/metric
   /guide/details/optimizer
   /guide/details/scheduler
   /guide/details/trainer
   /guide/details/callbacks
   /guide/details/logger
   /guide/details/misc
   /guide/details/resume
   /guide/details/finetune

Precision (dtype)
-----------------

Set ``dtype.model`` to ``float32`` or ``float64``. Graph data and geometry
remain float64. ``dtype.autocast`` selects mixed precision for supported
network operations; ``dtype.matmul`` selects IEEE or TF32 FP32 matrix
multiplication. Do not set ``trainer.precision`` independently.
See :doc:`/guide/environment_variables` for environment overrides.

.. yaml-config:: ../../../examples/train/TACE/tace.yaml
   :path: dtype
