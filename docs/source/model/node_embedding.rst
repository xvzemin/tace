Node embedding
==============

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
