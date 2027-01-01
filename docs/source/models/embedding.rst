Embedding
=========

Node embeddings encode the central element. Edge embeddings supply
additional information about the two endpoints of a directed edge.

Node embedding
--------------

All node embeddings return ``num_channel`` scalar features per atom.
With multiple heads, each atom also receives the embedding of its
structure's fidelity. A single-head model has no fidelity table.
Geometry first enters through the :doc:`interaction <interaction>`.

The default ``model.config.node_embedding.type: element`` looks up the
element embedding. ``linear`` is an alias for ``element``.

.. math::

   \mathbf h_i^{\mathrm{element}} = \mathbf E_{Z_i} + \mathbf F_{f_i}.

The ``periodic_table`` embedding concatenates the column, period and
orbital block embeddings and projects them together:

.. math::

   \mathbf h_i^{\mathrm{periodic}} =
   \mathbf h_i^{\mathrm{element}}
   + \operatorname{SiLU}\!\left(\operatorname{Linear}
   [\mathbf G_{g_i} \Vert \mathbf P_{p_i} \Vert \mathbf B_{b_i}]\right).

The ``group`` table uses the 32-column long form with Sc, Y, Lu and Lr
in the same column. The f block spans La–Yb and Ac–No. He shares a
column with Ne but belongs to the s block. The ``block`` rows follow
the order s, p, d, f. Each table has ``num_channel`` features per row.

Charge and spin
^^^^^^^^^^^^^^^

``element_charge_spin`` and ``periodic_table_charge_spin``
look up the graph's ``total_charge`` :math:`Q` and ``total_spin`` (spin
multiplicity :math:`M`) in separate trainable tables. They add the same
correction to each atom before the first interaction:

.. math::

   \mathbf h_i^{(0)} = \mathbf h_i^{\mathrm{base}}
     + \operatorname{SiLU}\!\left(\mathbf E^{Q}_{\widehat Q+100}
     + \mathbf E^{M}_{\widehat M}\right).

The graph stores both inputs as floating-point values, with zero for
missing fields. Only the lookup indices :math:`\widehat Q` and
:math:`\widehat M` are rounded. Ties round away from zero, so −0.5 maps
to −1 and 2.5 maps to 3. After rounding, charge must be between −100 and
100 and multiplicity between 0 and 100. Row 0 represents missing spin,
not a singlet.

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

Edge update
-----------

``model.config.edge_update.type`` accepts ``identity`` (no element update)
or ``element2`` (separate source- and target-element embeddings used by
the radial MLP).

.. dropdown:: Node API

   .. autoclass:: tace.models.spherical.node.ElementNodeEmbedding
      :no-members:

   .. autoclass:: tace.models.spherical.node.PeriodicTableNodeEmbedding
      :no-members:

   .. autoclass:: tace.models.spherical.node.ElementChargeSpinNodeEmbedding
      :no-members:

   .. autoclass:: tace.models.spherical.node.PeriodicTableChargeSpinNodeEmbedding
      :no-members:

.. dropdown:: Edge API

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

   .. autoclass:: tace.models.spherical.edge.IdentityEdgeUpdate
      :no-members:
      :show-inheritance:

   .. autoclass:: tace.models.spherical.edge.Element2EdgeUpdate
      :no-members:
      :show-inheritance:
