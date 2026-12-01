Node update
===========

``model.config.node_update.type`` runs after each interaction and before its
product. The default ``identity`` leaves the features unchanged.
``coordination_charge_spin`` concatenates six invariant scalar channels to the
node features. The product's input linear mixes these channels with the
existing invariant scalars.
For coordination :math:`D_i=\sum_j f_{\rm cut}(r_{ij})`, the two inputs are
:math:`\log(1+D_i/\bar n)` and :math:`D_i/(D_i+\bar n)`, where
:math:`\bar n` is the training-set average neighbor count. The other four
inputs are the per-atom and scaled total charge and spin defined in
:doc:`node_embedding`, broadcast from each structure to its atoms.

.. autoclass:: tace.models.spherical.base.NodeUpdate
   :no-members:

.. autoclass:: tace.models.spherical.node.IdentityNodeUpdate
   :no-members:
   :show-inheritance:

.. autoclass:: tace.models.spherical.node.CoordinationChargeSpinNodeUpdate
   :no-members:
   :show-inheritance:
