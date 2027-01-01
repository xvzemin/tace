Optimization
============

In :download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`,
set ``loss`` for training, ``synth_metric`` for model selection and
``optimizer`` and ``scheduler`` for the weight updates.

.. _config-loss:

Loss
----

Keep all four lists in the same order. Use ``{}`` for default arguments,
even when every loss uses its defaults.

.. dropdown:: Example: loss

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: loss

A loss name starts with the reduction and ends with the property.
``mse_per_atom_energy`` compares energy per atom. ``mse_forces`` compares
force components. Do not add ``per_atom`` to an already atomic property.
TACE evaluates losses in float64.

.. dropdown:: Train on free atoms only

   Keep ``forces`` in ``loss_property`` and set ``l2mae_free_forces`` to average
   vector errors over labelled free atoms. The same mask applies to
   ``mae_free_forces``, ``mse_free_forces``, ``huber_free_forces`` and
   ``huber_conditional_free_forces``. With no free labels the term is zero.

   Rebuild caches that lack ``fixed``. Validation reports ``forces``,
   ``free_forces`` and ``fixed_forces`` separately and omits empty groups.

.. dropdown:: Weight individual elements

   Per-atom losses accept ``element_weights`` in increasing atomic-number
   order, one value per model element. The default is 1 for every element.
   ``recommended_forces_element_weights`` in the statistics file lists
   suggestions for :math:`\alpha=0,0.25,0.5,0.75,1`.

   For element :math:`Z`, it estimates
   :math:`A_Z=\pi_Z\langle\|\mathbf F\|^2/3\rangle_Z` and uses
   :math:`w_Z\propto A_Z^{-\alpha}`. The weights are clipped to ``[0.25, 4.0]``
   and normalized to have atom-count-weighted mean one. These values are
   recommendations only; copy the selected list into the loss configuration:

   .. code-block:: yaml

     loss_function_name:
       - mse_per_atom_energy
       - huber_forces
     loss_function_kwargs:
       - {}
       - {huber_delta: 0.01, element_weights: [1.0, 2.0]}

.. dropdown:: Combine losses or split a direct Hessian by atom pair

   Repeat a property to apply several losses to one prediction. For example,
   combine force MAE and MSE and fit the two parts of a direct Hessian separately:

   .. code-block:: yaml

      loss:
        _target_: tace.training.loss.NormalLoss
        loss_property: [energy, forces, forces, direct_hessian, direct_hessian]
        loss_function_name:
          - mse_per_atom_energy
          - mae_forces
          - mse_forces
          - mse_diagonal_direct_hessian
          - huber_off_diagonal_direct_hessian
        loss_property_weights: [1.0, 2.0, 0.5, 1.0, 3.0]
        loss_function_kwargs:
          - {}
          - {}
          - {}
          - {}
          - {huber_delta: 0.01}

   Each Hessian block contains all nine Cartesian components of an atom pair.
   Place ``diagonal`` after the loss type for self pairs or ``off_diagonal`` for
   distinct ordered pairs. The unsuffixed loss, such as ``mse_direct_hessian``,
   uses all pairs. MAE, MSE, Huber and L2MAE each support both qualifiers.
   Each term averages only its selected blocks. A single atom contributes no
   off-diagonal blocks.

   ``reduction: structure`` averages within each labeled structure, then over
   structures with selected blocks. ``reduction: component`` pools entries across
   structures. L2MAE uses a Frobenius norm per block instead of individual entries.
   ``UncertaintyLoss`` learns one weight per term. Metrics count each property once.

Conservative Hessians
---------------------

Use ``hessian`` for the curvature of the learned energy. Unlike
``direct_hessian``, this requires no separate readout. To train without
building the predicted matrix, compare Hessian-vector products (HVPs).
The reference data still needs the full Cartesian Hessian in eV/Å².

.. code-block:: yaml

   loss:
     _target_: tace.training.loss.NormalLoss
     loss_property: [energy, forces, hessian]
     loss_function_name: [mse_per_atom_energy, mae_forces, mse_hvp_hessian]
     loss_property_weights: [1.0, 1.0, 1.0]
     loss_function_kwargs: [{}, {}, {}]

Only structures with positive ``hessian_weight`` contribute to this term.
Use ``k`` random sign directions per structure (default 1). Set ``delta: null``
for automatic differentiation or a positive displacement in Å for centered
force differences. For finite differences, set
``model.config.dropout.stochastic_depth: 0``.

**Validation and test always evaluate the full Hessian.** Structures with
and without Hessian labels run separately. Metrics cover the complete
matrix, diagonal blocks and off-diagonal blocks.

.. dropdown:: HVP reductions and finite differences

   - ``mse_hvp_hessian`` divides the squared response error by :math:`9N^2 k`
     for :math:`N` atoms. With exact derivatives this estimates the full
     Hessian component MSE without bias.
   - ``mae_hvp_hessian`` and ``huber_hvp_hessian`` average over the :math:`3Nk`
     response components. The Huber threshold is ``huber_delta`` (default 0.01).
   - ``l2mae_hvp_hessian`` averages the Euclidean norm of each three-component
     response error over atoms and directions.

   Only the MSE estimates the corresponding full-matrix loss. Use
   ``reduction: structure`` (default) to average per structure or
   ``reduction: component`` to pool the corresponding counts across structures.
   Multiple HVP losses share one calculation and must agree on ``k`` and ``delta``.

   ``hvp_mae`` and ``hvp_rmse`` measure projected components, not individual
   matrix entries. Use the full Hessian loss for diagonal or off-diagonal
   supervision. Do not combine projected and full losses on ``hessian`` in
   the same run. A prediction without probes returns the complete Hessian.
   Conservative Hessian training defaults to IEEE matrix multiplication.

   For centered force differences, set e.g. ``{k: 2, delta: 0.001}``.
   This displaces each Cartesian component by ±0.001 Å and reuses the original
   neighbor list, so choose a step that does not cross the cutoff. It avoids
   third derivatives at the cost of two extra force evaluations per probe and
   finite-difference error. Energy, force and stress labels still apply to the
   undisplaced structure. The two displacements run together on disconnected
   copies of the same graph. Set ``model.config.dropout.stochastic_depth: 0``
   for finite-difference training: different residual paths would contaminate
   the difference. Small displacements also amplify rounding errors. Prefer
   IEEE FP32 or FP64 over TF32 for force differences.

.. _config-metric:

Validation metric
-----------------

Metric names combine the stage, property and reduction, such as
``val/energy_mae``, ``val/energy_per_atom_rmse`` or ``val/forces_mae``.
``train/loss_step`` records the current batch loss. ``train/loss_epoch`` records
the graph-count-weighted mean since the start of the epoch. Each validation
reports ``val/loss`` over the validation split.

``synth_metric`` configures the mixing weights for the validation-only composite
metric ``val/synth_metric``.

.. dropdown:: Example: synth_metric

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: synth_metric

.. _config-optimizer:

Optimizer
---------

Set ``optimizer._target_`` to the optimizer class and supply its arguments,
such as ``lr`` and ``weight_decay``. The base configuration uses
`AdamW <https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html>`__.
:download:`examples/train/benchmark/3BPA/o3_muon.yaml <../../../../examples/train/benchmark/3BPA/o3_muon.yaml>`
overrides the optimizer in the :doc:`3BPA configuration <index>` with hybrid Muon.

.. dropdown:: Example: optimizer

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: optimizer

.. _config-scheduler:

Learning rate scheduler
-----------------------

Set ``scheduler._target_`` to the schedule and ``extra.interval`` to
``epoch`` or ``step``. For a validation-driven scheduler such as
`ReduceLROnPlateau <https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html>`__,
set ``extra.monitor`` to a logged validation metric.

.. dropdown:: Example: scheduler

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: scheduler
