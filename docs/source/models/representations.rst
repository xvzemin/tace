Representations
===============

In :doc:`/equivariantx/api/o3`, a degree-:math:`\ell` feature has
:math:`2\ell+1` independent components. In :doc:`/equivariantx/api/co3`,
a symmetric traceless tensor of rank :math:`\ell` carries the same
information in :math:`3^\ell` entries.

In a local frame aligned with the bond, :doc:`/equivariantx/api/o2` uses
one component for order :math:`m=0` and two for each :math:`m>0`.
:doc:`/equivariantx/api/co2` stores the same information in :math:`2^m`
entries per channel. In both cases, a change of basis preserves the
rotation and parity of the feature.

.. image:: /../../figures/arch.svg
   :alt: Global and local representations in spherical and Cartesian spaces, including time reversal.
   :width: 100%

A trained model can therefore change representation without refitting **if
its operators are transformed together**. Matching the angular cutoff alone
is not sufficient: the two architectures must also match coupling paths,
channel weights, normalization and readout. Changing the set of paths or the
message-passing architecture is a change of model, not a basis conversion.

TACE's spherical :math:`O(3)` convention follows
`e3nn <https://docs.e3nn.org/en/stable/>`__. The
`Cartesian TACE paper <https://arxiv.org/abs/2509.14961>`__ describes the
irreducible Cartesian construction. See the
`local-frame paper <https://arxiv.org/abs/2608.16592>`__
and the `TECE paper <https://arxiv.org/abs/2607.10664>`__ for edge features
and radial rotary attention. See :doc:`/equivariantx/index` for operators in the
four spaces and :doc:`/tutorials/training/conversion` to convert a checkpoint.

Cartesian TACE
--------------

Set ``model.config._target_: tace.models.CartesianTACE`` as in
:download:`examples/train/benchmark/3BPA/co3.yaml <../../../examples/train/benchmark/3BPA/co3.yaml>`.
This example inherits the :doc:`3BPA configuration </tutorials/configuration/index>`.
For supported matching architectures,
:doc:`/tutorials/training/conversion` converts the complete eager model in either direction.

``atomic_basis.type: cgtp`` uses native Cartesian :math:`O(3)` contractions.
The Cartesian :math:`O(2)` blocks ``uv_o2`` and ``uu_o2`` restrict features
to the plane perpendicular to the bond. The compact
``so2``/RRA block is a different implementation. See :doc:`/equivariantx/index` for the operators.

.. dropdown:: Conversion API

   .. autofunction:: tace.checkpoint.convert_basis

.. _magnetic-symmetries:

Spin rotations and time reversal
--------------------------------

A non-SOC potential is invariant under a common rotation of all spins
independent of the lattice. With spin–orbit coupling (SOC), a joint rotation
of the lattice and the spins remains a symmetry, but rotating only the
spins can change the energy. This is why the :doc:`magnetic training guide
</tutorials/extensions/mtace>` starts with different model choices for CrN and Fe-DeepSpin.

Spatial parity and time reversal distinguish different operations. A magnetic
moment is an axial vector: spatial inversion leaves it unchanged, while time
reversal flips its sign. The `mTACE paper <https://arxiv.org/abs/2608.16592>`__
describes the parity conventions used by the magnetic models.

For the local magnetic interaction, ``angular_basis.use_spin_orbit_coupling``
selects the spin rotation rule. The following are symmetries of the energy
by construction, not symmetries learned from augmented data:

.. list-table::
   :header-rows: 1

   * - SOC
     - ``parity``
     - e3nn
     - Guaranteed symmetry
   * - On
     - ``false``
     - Standard
     - :math:`SO(3)` (joint rotations)
   * - On
     - ``true``
     - Standard
     - :math:`O(3)`
   * - On
     - ``true``
     - :ref:`Time-reversal build <install-time-reversal>`
     - :math:`O(3)\times\mathbb Z_2^{\mathcal T}`
   * - Off
     - ``true``
     - Either
     - :math:`O(3)_{\mathrm{space}}\times SO(3)_{\mathrm{spin}}\times\mathbb Z_2^{\mathcal T}`
