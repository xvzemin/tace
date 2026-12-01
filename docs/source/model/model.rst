Model building blocks
=====================

``tace.models.SphericalTACE`` is the default model. Select
``tace.models.CartesianTACE`` through ``model.config._target_`` for Cartesian
storage. For trained weights see :doc:`/guide/conversion`. Their components are in ``tace.models.spherical`` and
``tace.models.cartesian``. For ``.pt`` parameter-dictionary models, saved
configuration names using ``e3nnTACE``, ``cartTACE``, ``_e3nn`` or ``_cart``
are resolved during loading. This compatibility does not cover serialized
model objects; new code uses the names above.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   node_embedding.rst
   edge_embedding.rst
   node_update.rst
   edge_update.rst
   inter.rst
   prod.rst
   cartesian.rst

Learned pair energy
-------------------

Set ``model.config.short_range.two_body_energy.enable: true`` to add a learnable symmetric
pair term in eV (default: ``false``). ``TwoBodyEnergy`` uses the main convolution's
radial features before its cutoff envelope, with the same distance transform
and number of modes. Use ``gaussian``, ``bessel``, or a single fixed order such
as ``j0`` or ``j2``. Degree-dependent ``jn``, ``spb``, ``ejn`` and per-degree mode
counts are not supported. There is no separate pair-basis setting.

All fidelities share one bias-free projection of the element embedding. With
``linear`` it uses the element lookup. With ``linear_periodic_table_charge_spin``
it uses the 64 chemical channels before projection to the node width. The
projection has initial standard deviation :math:`0.05/\sqrt{d}` for input width
:math:`d`. A :math:`C^3` envelope on the true distance switches off the pair
energy over the last 1 Å (half the cutoff for cutoffs below 2 Å). The term is
added after the atomic scale and shift, independently of ZBL.

Short-range ZBL repulsion
-------------------------

Set ``short_range.zbl.enable: true`` to add the per-atom repulsion.
With ``short_range.zbl.trainable: false`` (default), the screening parameters
are fixed. With ``true``, the screening-length prefactor and exponent are
trainable. Both modes use ``radial_basis.cutoff_fn`` and,
for polynomial envelopes, ``radial_basis.polynomial_cutoff``, with the sum of
the two covalent radii as the pair cutoff.

.. _hyff-long-range:

HyFF long-range energy
----------------------

Install the optional :doc:`HyFF dependency </install/install>` and enable one
long-range head in the training configuration. For Mat-Pro electrostatics:

.. code-block:: yaml

   model:
     config:
       long_range:
         hyff:
           enable: true
           hyff_arguments:
             long_range_mode: periodic_ewald

For the Mol-Pro charge, atomic dipole and Becke–Johnson dispersion terms, set
``long_range_mode: spme_qeq_dipole_bj``. Use a model with a final polar-vector
(``1o``) block for this mode. Both modes use the last invariant node scalars
and the initial element embedding. Charges sum to the structure's
``total_charge`` (in elementary charges, neutral when absent).
The material and molecular defaults are respectively:

.. list-table::
   :header-rows: 1

   * - Parameter in ``hyff_arguments``
     - ``periodic_ewald``
     - ``spme_qeq_dipole_bj``
   * - ``sigma_spme`` (Å)
     - 1.6
     - 1.15
   * - Short-range ``switch``
     - ``c3``
     - ``c2``
   * - ``use_dispersion``
     - false
     - true

Leave these three options at ``null`` to use the defaults for the selected mode. The
`TACE example <https://github.com/xvzemin/tace/blob/main/example/train/TACE/tace.yaml>`__
lists all settings. ``local_cutoff`` bounds only the element-width correction;
it must not exceed the graph cutoff. Include all directed neighbors inside
this radius. Nonperiodic structures use all pairs.
Fully periodic structures use the reciprocal sum or the SPME mesh.
Mixed batches of isolated and three-dimensionally periodic graphs are supported,
but partial periodicity is not.

The output ``energy`` includes ``hyff_energy`` (eV per graph); forces and
stress differentiate the total energy. ``node_energy`` excludes long-range
energy. Inspect ``hyff_latent_charges`` (e), ``hyff_latent_dipoles`` (e Å)
and ``hyff_dispersion_amplitudes`` (√eV Å³) for the internal quantities.
Disabled multipoles or dispersion return ``None``. A supervised ``charges``
target retains its independent TACE readout.

Use the eager training or inference model. Do not combine HyFF with LES,
ML-IAP domain decomposition, graph AOTI export, or local edge forces and
atomwise virials/stresses. For the upstream equations see the
`HyFF technical report <https://github.com/Tencent-Hunyuan/Hyra-results/blob/main/AI4Science/hyff/paper/HyFF_Technical_Report.pdf>`__.

Legacy model building blocks
----------------------------

Cutoff placement
   Always set ``radial_basis.apply_cutoff: false`` for new models. This applies
   the cutoff to the convolution weights or the final edge message, after the
   radial MLP. With ``true``, only the radial basis is multiplied by the
   cutoff, so a biased MLP can still produce nonzero weights at the cutoff.

Density normalization without a cutoff
   ``atomic_basis.scatter_norm: no_cutoff_density`` retains a development bug
   solely for compatibility with existing models. It omits the cutoff from
   each neighbor's contribution to the learned density, so the normalization
   can jump when a neighbor leaves the cutoff. For new models that use learned
   density normalization, set ``atomic_basis.scatter_norm: density`` and
   ``radial_basis.apply_cutoff: false``. This applies the cutoff to the
   density denominator as well as to the message.

Scale and shift for isolated atoms
   With ``scale_shift.all_atoms: false``, enabled scales and shifts are set to
   zero for a graph with exactly one atom and no edges. This does not affect
   the separate atomic reference energy. Two disconnected atoms in a single
   graph do not trigger the exception, nor does a one-atom periodic cell with
   image edges. For new training, set ``scale_shift.all_atoms: true`` to use
   the same affine map for all atoms, and include isolated-atom energy labels
   consistent with the training data.

Radial rotary attention
   TECE-OAM-RRA-1.0 retains its local :math:`SO(2)` interaction. The radial
   projection supplies a per-head bias :math:`b_h(r)` and phase
   :math:`\theta_h(r)`. The logit is a scaled query–rotated-key dot product
   plus :math:`b_h(r)`: the scale includes a learned per-head temperature,
   while the additive bias already encodes distance even at zero phase.
   Reflection reverses the sign of the rotation angle :math:`m\theta_h(r)`,
   so a general nonzero phase does not preserve local :math:`O(2)`. A real
   scalar multiplier and radial bias do not themselves break reflections.
   For new local :math:`O(2)` models, select ``atomic_basis.type: uv_o2``
   or ``uu_o2``; leave the released model unchanged.
