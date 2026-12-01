Edge embedding
==============

``model.config.edge_embedding.type`` accepts ``identity``, ``linear``,
``nonlinear``, ``element`` or ``element2``. For element-dependent convolution
weights, ``element`` shares a table between the two endpoints and ``element2``
uses separate tables. For example:

.. code-block:: yaml

   model:
     config:
       edge_embedding: {type: element}
       edge_update: {type: identity}
       radial_basis: {apply_cutoff: false}

.. autoclass:: tace.models.spherical.edge.IdentityEdgeEmbedding
   :no-members:

.. autoclass:: tace.models.spherical.edge.ElementEdgeEmbedding
   :no-members:

.. autoclass:: tace.models.spherical.edge.LinearEdgeEmbedding
   :no-members:

.. autoclass:: tace.models.spherical.edge.Element2EdgeEmbedding
   :no-members:

.. autoclass:: tace.models.spherical.edge.NonLinearEdgeEmbedding
   :no-members:
