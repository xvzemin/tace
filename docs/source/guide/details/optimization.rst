Optimization
============

Use ``loss`` to train the model and ``synth_metric`` to combine validation
metrics. The optimizer updates the parameters, and the scheduler sets the
learning rate. The YAML extracts below come from the `base training file
<https://github.com/xvzemin/tace/blob/main/examples/train/TACE/tace.yaml>`__.

.. _config-loss:

Loss
----

List targets in ``loss_property``. Supply one entry per target, in the same
order, in ``loss_function_name``, ``loss_property_weights`` and
``loss_function_kwargs``. For example, ``mse_energy_per_atom`` compares
energies per atom; ``mse_forces`` compares force components.

Registered losses evaluate floating predictions, targets, and reductions in
float64, independently of the network dtype or autocast setting. Gradients
remain connected to the original predictions. No loss-precision option is needed.

- For properties that are already *per-atom* quantities,
  the ``per_atom`` suffix is not required and is not supported.
- ``loss_function_kwargs`` supplies extra arguments for each loss function.
  For example, use ``{huber_delta: 0.01}`` with a Huber loss.
  Parameters are checked.
- Every loss whose property has per-atom scope accepts ``element_weights``.
  The list must contain one value for every element in the model's element table and must
  follow increasing atomic-number order. Omitting ``element_weights`` is equivalent to
  assigning weight ``1.0`` to every element. During force-statistics calculation,
  TACE reports candidate lists under ``recommended_force_element_weights`` for
  :math:`\alpha=0`, :math:`0.25`, :math:`0.5`, :math:`0.75`, and :math:`1`.
  For element :math:`Z`, it estimates
  :math:`A_Z=\pi_Z\langle\|\mathbf F\|^2/3\rangle_Z` and uses
  :math:`w_Z\propto A_Z^{-\alpha}`. The weights are clipped to ``[0.25, 4.0]``
  and normalized to have atom-count-weighted mean one. These values are
  recommendations only; copy the selected list into the loss configuration:

  .. code-block:: yaml

    loss_function_name:
      - mse_energy_per_atom
      - huber_forces
    loss_function_kwargs:
      - {}
      - {huber_delta: 0.01, element_weights: [1.0, 2.0]}

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: loss

.. _config-metric:

Validation metric
-----------------

Metric names combine the stage, property and reduction, such as
``val/energy_mae``, ``val/energy_per_atom_rmse`` or ``val/forces_mae``.
Loss is available as ``train/loss`` and ``val/loss``.

``synth_metric`` configures the mixing weights for the validation-only composite
metric ``val/synth_metric``.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: synth_metric

.. _config-optimizer:

Optimizer
---------

Set ``optimizer._target_`` to the optimizer class and supply its arguments,
such as ``lr`` and ``weight_decay``. The base configuration uses
`AdamW <https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html>`__.
For the hybrid Muon configuration, see the
`3BPA example <https://github.com/xvzemin/tace/blob/main/examples/train/benchmark/3BPA/o3_muon.yaml>`__.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: optimizer

.. _config-scheduler:

Learning rate scheduler
-----------------------

Set ``scheduler._target_`` to the schedule and ``extra.interval`` to
``epoch`` or ``step``. For a validation-driven scheduler such as
`ReduceLROnPlateau <https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html>`__,
set ``extra.monitor`` to a logged validation metric. The YAML below also shows
step-based options.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: scheduler
