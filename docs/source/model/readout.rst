Readout
=======

For energy prediction, each selected layer maps its node descriptors to
one scalar per atom for the requested fidelity. With
``model.config.readout_emlp.use_alllayer: false`` only the final descriptor
is used. With ``true``, the contributions of all layers are summed.
This switch does not affect :doc:`Polar or LES <les>`. Both use only the
final short-range descriptor.

``model.config.readout_emlp.type`` defaults to ``mlp``. Set it to ``glu``
for hidden layers of the form ``value * silu(gate)``. Each hidden linear map
produces both branches; ``hidden`` specifies the width after gating.
The final output map remains linear. Tensor readouts use invariant scalar
gates and carry those scalars between hidden layers.

Atomic reference energies
-------------------------

``AtomicEnergy`` looks up element- and fidelity-dependent atomic reference
energies, which are added after scale and shift.

.. note::

   TACE/TECE use isolated atoms with reference energy labels as training
   constraints to provide a physical prior. We typically keep isolated atoms
   at no more than 1% of the training structures.

For a nonmagnetic potential without additional energy terms, the energy
for one structure is

.. math::

   E = \sum_i \left(E^0_{Z_i} + s_{Z_i}
      \sum_{k\in\mathcal K} f_k(h_i^{(k)}) + b_{Z_i}\right).

Here :math:`\mathcal K` denotes the selected layers. The scale and shift
default to one and zero when disabled. See :ref:`legacy-blocks` for
the isolated-atom convention in older models.

ZBL repulsion
-------------

See :doc:`short_range` for how TACE adds ZBL repulsion before or after
scaling the learned energy.
