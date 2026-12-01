Node embedding
==============

``model.config.node_embedding.type: linear`` (default) uses a learned element
lookup table. Set ``linear_periodic_table_charge_spin`` for the chemical initialization of
`HyFF Mat-Pro <https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff>`_:
sum 64-channel element, period, group and block embeddings with a linear
projection of four element priors, then project to ``model.config.num_channel``
scalar channels. At the input to the first interaction only, add a zero-initialized
linear projection of :math:`(Q/N,2S/N,Q/4,2S/4)`. Graph fields
``total_charge`` and ``total_spin`` provide :math:`Q` and :math:`2S`
(spin multiplicity minus one), respectively. Missing fields are zero.
The element table used for pair energy does not include this graph state.

.. autoclass:: tace.models.spherical.node.LinearNodeEmbedding
   :no-members:

.. autoclass:: tace.models.spherical.node.LinearPeriodicTableChargeSpinNodeEmbedding
   :no-members:
