.. _config-loss:

Loss functions
==============

In the ``loss`` section of
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`,
match each property with a function, a weight and an argument dictionary
in the same order. Use ``{}`` for defaults. Repeat a property to combine losses.

For example, :download:`examples/train/benchmark/3BPA/o3.yaml <../../../../examples/train/benchmark/3BPA/o3.yaml>`
weights the force loss ten times as heavily as the energy loss:

.. yaml-config:: ../../../../examples/train/benchmark/3BPA/o3.yaml
   :path: loss

Choose a loss
-------------

The prefix selects how to measure the prediction error :math:`r`. A force error
of :math:`(3,4,0)` on one atom gives ``mae_forces`` of :math:`7/3` but
``l2mae_forces`` of :math:`5`.

.. list-table::
   :header-rows: 1

   * - Prefix
     - What is averaged
   * - ``mse``
     - Squared component error :math:`r^2`.
   * - ``mae``
     - Absolute component error :math:`|r|`.
   * - ``l2mae``
     - Vector norm :math:`\lVert\mathbf r\rVert_2` or matrix Frobenius norm. For scalars this equals MAE.
   * - ``huber``
     - :math:`r^2/2` for :math:`|r|\leq\delta`, otherwise :math:`\delta(|r|-\delta/2)`.
       Set ``huber_delta`` to change :math:`\delta` (default 0.01).

The last part of the name is the :doc:`property <../reference/properties>`.
For example, ``mse_per_atom_energy`` divides each structure's energy error by
its atom count **before** squaring. Use ``mse_energy`` for total energies.

.. dropdown:: Weights and optional arguments

   * ``tace.training.loss.NormalLoss`` sums the weighted terms. Set
     ``normalize: true`` to divide the weights by their sum.
   * ``tace.training.loss.UncertaintyLoss`` learns a weight for each term.
     Set ``loss._target_`` to this class and supply positive initial weights.
   * Set ``loss_weights`` on a :doc:`dataset source <dataset>` to change
     how much its labels contribute without changing the sampling rate.
   * For atom-level losses, ``element_weights`` takes one value per model
     element in increasing atomic-number order. For example, use
     ``{huber_delta: 0.02, element_weights: [1.0, 2.0]}`` for
     ``huber_forces`` in a two-element model.

Force losses
------------

Keep ``forces`` in ``loss_property``. Use ``l2mae_forces`` for all atoms or
``l2mae_free_forces`` to average over labeled free atoms only.
TACE marks an atom as ``fixed`` if explicitly flagged or if ASE constraints
or ``move_mask`` block all three axes. If no atom is free, the free-force
loss is zero. Energy and stress losses are unchanged.

.. dropdown:: Conditional Huber and direct-force regularization

   * ``huber_conditional_forces`` reduces the Huber threshold for large
     reference forces. At force norms of 100, 200 and 300 eV/Å, the factor
     applied to ``huber_delta`` changes from 1 to 0.7, 0.4 and 0.1, respectively.
   * ``huber_conditional_free_forces`` applies the same rule to free atoms only.
   * ``mse_curl_direct_forces`` penalizes a sampled difference between
     transposed entries of the force Jacobian. Use it alongside a
     ``direct_forces`` loss, not as a replacement for force labels.
     Positions must require gradients before the forward pass.

.. _conservative-hessians:

Hessian losses
--------------

Use ``hessian`` for energy derivatives or ``direct_hessian`` for
:doc:`HIP-TACE <../extensions/hip_tace>`. Both use a full reference Hessian
in eV/Å². Missing labels do not contribute.

* ``mse_hessian`` compares all atom pairs.
* ``mse_diagonal_hessian`` selects the full :math:`3\times3` blocks with
  :math:`i=j`. ``mse_off_diagonal_hessian`` selects :math:`i\ne j`.
  Use two terms to weight them separately.
* ``reduction: structure`` (default) averages within each structure first.
  ``reduction: component`` pools entries across structures. L2MAE counts
  atom-pair blocks instead of individual entries.

.. dropdown:: Train with Hessian–vector products (HVPs)

   Compare the action of the Hessian on random directions instead of
   building the full predicted matrix during training. In ``tace.yaml``,
   keep ``loss._target_`` and replace the four lists:

   .. code-block:: yaml

      loss:
        loss_property: [energy, forces, hessian]
        loss_function_name: [mse_per_atom_energy, mae_forces, mse_hvp_hessian]
        loss_property_weights: [1.0, 1.0, 1.0]
        loss_function_kwargs: [{}, {}, {k: 1, delta: null}]

   ``k`` is the number of random sign directions per structure. Use
   ``delta: null`` for automatic differentiation or a positive step in Å
   for centered force differences. The latter requires
   ``model.config.dropout.stochastic_depth: 0``.

   With exact derivatives, ``mse_hvp_hessian`` estimates the full Hessian MSE.
   MAE and Huber average projected components; L2MAE averages the three-component
   response norm per atom and direction.

   All HVP terms must share ``k`` and ``delta``. Do not mix projected and full
   losses on ``hessian``. Validation and test use the full Hessian.

Loss names by property
----------------------

Use the property name in ``loss_property`` and one of the listed names in
``loss_function_name``. A loss requires a model that predicts that property.

.. dropdown:: Energy and forces

   ``energy``
      * Total: ``mse_energy``, ``mae_energy``, ``l2mae_energy``, ``huber_energy``
      * Per atom: ``mse_per_atom_energy``, ``mae_per_atom_energy``,
        ``l2mae_per_atom_energy``, ``huber_per_atom_energy``

   ``forces``
      * All atoms: ``mse_forces``, ``mae_forces``, ``l2mae_forces``, ``huber_forces``
      * Free atoms: ``mse_free_forces``, ``mae_free_forces``, ``l2mae_free_forces``,
        ``huber_free_forces``
      * Conditional: ``huber_conditional_forces``
      * Conditional, free atoms: ``huber_conditional_free_forces``

   ``direct_forces``
      * All atoms: ``mse_direct_forces``, ``mae_direct_forces``, ``l2mae_direct_forces``,
        ``huber_direct_forces``
      * Curl penalty: ``mse_curl_direct_forces``

.. dropdown:: Stress and virials

   Voigt losses use the six independent components instead of all nine matrix entries.

   ``stress``
      * Full tensor: ``mse_stress``, ``mae_stress``, ``l2mae_stress``, ``huber_stress``
      * Voigt: ``mse_voigt_stress``, ``mae_voigt_stress``, ``l2mae_voigt_stress``,
        ``huber_voigt_stress``

   ``direct_stress``
      * Full tensor: ``mse_direct_stress``, ``mae_direct_stress``, ``l2mae_direct_stress``,
        ``huber_direct_stress``
      * Voigt: ``mse_voigt_direct_stress``, ``mae_voigt_direct_stress``,
        ``l2mae_voigt_direct_stress``, ``huber_voigt_direct_stress``

   ``virials``
      * Total: ``mse_virials``, ``mae_virials``, ``l2mae_virials``, ``huber_virials``
      * Per atom: ``mse_per_atom_virials``, ``mae_per_atom_virials``,
        ``l2mae_per_atom_virials``, ``huber_per_atom_virials``

   ``direct_virials``
      * Per atom: ``mse_per_atom_direct_virials``, ``mae_per_atom_direct_virials``,
        ``l2mae_per_atom_direct_virials``, ``huber_per_atom_direct_virials``

.. dropdown:: Hessians

   ``hessian``
      * All pairs: ``mse_hessian``, ``mae_hessian``, ``l2mae_hessian``, ``huber_hessian``
      * Self pairs: ``mse_diagonal_hessian``, ``mae_diagonal_hessian``,
        ``l2mae_diagonal_hessian``, ``huber_diagonal_hessian``
      * Distinct pairs: ``mse_off_diagonal_hessian``, ``mae_off_diagonal_hessian``,
        ``l2mae_off_diagonal_hessian``, ``huber_off_diagonal_hessian``
      * HVP: ``mse_hvp_hessian``, ``mae_hvp_hessian``, ``l2mae_hvp_hessian``,
        ``huber_hvp_hessian``

   ``direct_hessian``
      * All pairs: ``mse_direct_hessian``, ``mae_direct_hessian``, ``l2mae_direct_hessian``,
        ``huber_direct_hessian``
      * Self pairs: ``mse_diagonal_direct_hessian``, ``mae_diagonal_direct_hessian``,
        ``l2mae_diagonal_direct_hessian``, ``huber_diagonal_direct_hessian``
      * Distinct pairs: ``mse_off_diagonal_direct_hessian``,
        ``mae_off_diagonal_direct_hessian``, ``l2mae_off_diagonal_direct_hessian``,
        ``huber_off_diagonal_direct_hessian``

.. dropdown:: Charges and electric response

   Polarization errors are wrapped by the cell vectors before division by the atom count.

   ``charges``
      * ``mse_charges``, ``mae_charges``, ``l2mae_charges``, ``huber_charges``

   ``direct_dipole``
      * Total: ``mse_direct_dipole``, ``mae_direct_dipole``, ``l2mae_direct_dipole``,
        ``huber_direct_dipole``
      * Per atom: ``mse_per_atom_direct_dipole``, ``mae_per_atom_direct_dipole``,
        ``l2mae_per_atom_direct_dipole``, ``huber_per_atom_direct_dipole``

   ``conservative_dipole``
      * Total: ``mse_conservative_dipole``, ``mae_conservative_dipole``,
        ``l2mae_conservative_dipole``, ``huber_conservative_dipole``
      * Per atom: ``mse_per_atom_conservative_dipole``,
        ``mae_per_atom_conservative_dipole``, ``l2mae_per_atom_conservative_dipole``,
        ``huber_per_atom_conservative_dipole``

   ``direct_polarizability``
      * Total: ``mse_direct_polarizability``, ``mae_direct_polarizability``,
        ``l2mae_direct_polarizability``, ``huber_direct_polarizability``
      * Per atom: ``mse_per_atom_direct_polarizability``,
        ``mae_per_atom_direct_polarizability``, ``l2mae_per_atom_direct_polarizability``,
        ``huber_per_atom_direct_polarizability``

   ``conservative_polarizability``
      * Total: ``mse_conservative_polarizability``, ``mae_conservative_polarizability``,
        ``l2mae_conservative_polarizability``, ``huber_conservative_polarizability``
      * Per atom: ``mse_per_atom_conservative_polarizability``,
        ``mae_per_atom_conservative_polarizability``,
        ``l2mae_per_atom_conservative_polarizability``,
        ``huber_per_atom_conservative_polarizability``

   ``polarization``
      * Per atom: ``mse_per_atom_polarization``, ``mae_per_atom_polarization``,
        ``l2mae_per_atom_polarization``, ``huber_per_atom_polarization``

   ``born_effective_charges``
      * ``mse_born_effective_charges``, ``mae_born_effective_charges``,
        ``l2mae_born_effective_charges``, ``huber_born_effective_charges``

.. dropdown:: Magnetic properties

   ``collinear_magnetic_forces``
      * ``mse_collinear_magnetic_forces``, ``mae_collinear_magnetic_forces``,
        ``l2mae_collinear_magnetic_forces``, ``huber_collinear_magnetic_forces``

   ``noncollinear_magnetic_forces``
      * ``mse_noncollinear_magnetic_forces``, ``mae_noncollinear_magnetic_forces``,
        ``l2mae_noncollinear_magnetic_forces``, ``huber_noncollinear_magnetic_forces``

   ``abs_final_collinear_magmoms``
      * ``mse_abs_final_collinear_magmoms``, ``mae_abs_final_collinear_magmoms``,
        ``l2mae_abs_final_collinear_magmoms``, ``huber_abs_final_collinear_magmoms``

   ``final_collinear_magmoms``
      * ``mse_final_collinear_magmoms``, ``mae_final_collinear_magmoms``,
        ``l2mae_final_collinear_magmoms``, ``huber_final_collinear_magmoms``

   ``final_noncollinear_magmoms``
      * ``mse_final_noncollinear_magmoms``, ``mae_final_noncollinear_magmoms``,
        ``l2mae_final_noncollinear_magmoms``, ``huber_final_noncollinear_magmoms``

   ``total_collinear_magmom``
      * Total: ``mse_total_collinear_magmom``, ``mae_total_collinear_magmom``,
        ``l2mae_total_collinear_magmom``, ``huber_total_collinear_magmom``
      * Per atom: ``mse_per_atom_total_collinear_magmom``,
        ``mae_per_atom_total_collinear_magmom``, ``l2mae_per_atom_total_collinear_magmom``,
        ``huber_per_atom_total_collinear_magmom``

   ``total_noncollinear_magmom``
      * Total: ``mse_total_noncollinear_magmom``, ``mae_total_noncollinear_magmom``,
        ``l2mae_total_noncollinear_magmom``, ``huber_total_noncollinear_magmom``
      * Per atom: ``mse_per_atom_total_noncollinear_magmom``,
        ``mae_per_atom_total_noncollinear_magmom``,
        ``l2mae_per_atom_total_noncollinear_magmom``,
        ``huber_per_atom_total_noncollinear_magmom``
