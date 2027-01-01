Models
======

A TACE layer alternates two operations. The **interaction** collects
messages from neighbors. The **product** couples those features at each
atom to describe its local environment. TECE also maintains an edge
representation.

.. _model-architecture:

Architecture
------------

For the standard TACE potential, the input consists of atomic numbers,
positions and, for periodic structures, a cell and boundary conditions.
Let :math:`h_i^{(k)}` be the state of atom :math:`i` at layer :math:`k`.
Ignoring residual connections, a layer computes

.. math::

   a_i^{(k)} = \sum_{j\in\mathcal N(i)}
      \mathcal I_k(h_j^{(k)},\mathbf r_{ij}),\qquad
   h_i^{(k+1)} = \mathcal P_k(a_i^{(k)}).

The initial state encodes the element. A scalar :doc:`readout` maps the
resulting node features to atomic energies. The model can add
:doc:`short-range nuclear repulsion <short_range>`.

``tace.models.SphericalTACE`` works in spherical space by default. To work in
Cartesian space, set ``model.config._target_`` to ``tace.models.CartesianTACE``.
For trained weights, see :doc:`/tutorials/training/conversion`.

TACE keeps only declared keys in ``model.config``, including nested options.
Missing options use their defaults. Invalid values and conflicting settings
still raise errors.

.. toctree::
   :maxdepth: 1
   :caption: Building blocks

   representations
   embedding
   radial
   interaction
   product
   normalization
   readout
   short_range

.. _legacy-blocks:

Settings in released models
---------------------------

For new models, apply the cutoff after the radial MLP
(``radial_basis.apply_cutoff: false``). Use ``scale_shift.all_atoms: true``
for a common scale and shift rule, including isolated atoms.

.. dropdown:: Cutoff, normalization and isolated atoms in older weights

   * ``radial_basis.apply_cutoff: true`` applies the envelope to the basis only.
     A biased MLP can still produce a nonzero message at the cutoff.
   * ``atomic_basis.scatter_norm: no_cutoff_density`` omits the envelope from
     the density denominator. This can cause jumps when a neighbor leaves.
     Use ``density`` for new models with learned normalization.
   * ``scale_shift.all_atoms: false`` sets scale and shift to zero for a single
     atom with no edges. The reference energy remains. Periodic image edges
     and two disconnected atoms do not trigger this exception.

.. dropdown:: TECE-OAM-RRA-1.0: radial rotary attention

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
