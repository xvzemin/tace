Edge update
===========

``model.config.edge_update.type`` accepts ``identity`` (no update),
``element2`` (element tables), or ``node2`` (node-conditioned). For ``node2``,
each layer normalizes invariant node scalars once, then projects source and
target independently to ``num_channel`` before gathering. This LayerNorm
is independent of ``radial_basis.mlp_norm``. For ``node2``, a null MLP norm uses
LayerNorm if the MLP input width differs from the radial-basis width.
An explicit ``identity``, ``layer_norm``, or ``rms_norm`` overrides this choice.

.. autoclass:: tace.models.spherical.edge.Node2EdgeUpdate
   :no-members:
   :show-inheritance:

.. autoclass:: tace.models.spherical.edge.IdentityEdgeUpdate
   :no-members:
   :show-inheritance:

.. autoclass:: tace.models.spherical.edge.Element2EdgeUpdate
   :no-members:
   :show-inheritance:
