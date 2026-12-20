Embedding
=========

Node embeddings encode the central element. Edge embeddings supply
additional information about the two endpoints of a directed edge.

Node embedding
--------------

``model.config.node_embedding.type: linear`` maps each element index to
``num_channel`` learned scalar features. Geometry first enters through
the :doc:`interaction <inter>`.

.. autoclass:: tace.models.spherical.node.LinearNodeEmbedding
   :no-members:

Set ``model.config.node_embedding.type: periodic_table`` to combine four
learned tables for element, column, period and orbital block:

.. math::

   \mathbf h_Z = \frac{\mathbf E_Z + \mathbf G_{g_Z} + \mathbf P_{p_Z}
   + \mathbf B_{b_Z}}{2}.

The ``group`` table uses the 32-column long form with Sc, Y, Lu and Lr
in the same column. The f block spans La–Yb and Ac–No. He shares a
column with Ne but belongs to the s block. The ``block`` rows follow
the order s, p, d, f. Each table has ``num_channel`` features per row.

.. autoclass:: tace.models.spherical.node.PeriodicTableNodeEmbedding
   :no-members:

Edge embedding
--------------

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

Edge update
-----------

``model.config.edge_update.type`` accepts ``identity`` (no element update)
or ``element2`` (separate source- and target-element embeddings used by
the radial MLP).

.. autoclass:: tace.models.spherical.edge.IdentityEdgeUpdate
   :no-members:
   :show-inheritance:

.. autoclass:: tace.models.spherical.edge.Element2EdgeUpdate
   :no-members:
   :show-inheritance:

The reserved field ``model.config.node_update`` accepts only ``{}``.
