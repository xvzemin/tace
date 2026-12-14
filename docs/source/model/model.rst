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
:doc:`short-range nuclear repulsion <short_range>` and
:doc:`long-range electrostatics <les>` independently.

``tace.models.SphericalTACE`` works in spherical space by default. To work in
Cartesian space, set ``model.config._target_`` to ``tace.models.CartesianTACE``.
For trained weights, see :doc:`/guide/conversion`.

For ``.pt`` parameter-dictionary models, saved
configuration names using ``e3nnTACE``, ``cartTACE``, ``_e3nn`` or ``_cart``
are resolved during loading. This compatibility does not cover serialized
model objects; new code uses the names above.

.. toctree::
   :maxdepth: 1
   :caption: Building blocks

   representations
   embedding
   radial
   inter
   prod
   normalization
   readout
   short_range
   les

.. _legacy-blocks:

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
