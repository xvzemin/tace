Edge update
===========

``model.config.edge_update.type`` accepts ``identity`` (no element update)
or ``element2`` (separate source- and target-element embeddings used by
the radial MLP).

.. autoclass:: tace.models.spherical.edge.IdentityEdgeUpdate
   :no-members:
   :show-inheritance:

.. autoclass:: tace.models.spherical.edge.Element2EdgeUpdate
   :no-members:
   :show-inheritance:
