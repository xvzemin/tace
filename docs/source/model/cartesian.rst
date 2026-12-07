Cartesian TACE
==============

Set ``model.config._target_: tace.models.CartesianTACE``. See the
`Cartesian training example <https://github.com/xvzemin/tace/blob/main/examples/train/benchmark/3BPA/co3.yaml>`__.
Cartesian support is under refactoring. For supported matching architectures,
:doc:`/guide/conversion` converts the complete eager model in either direction.

``atomic_basis.type: cgtp`` uses native Cartesian :math:`O(3)` contractions.
The local :math:`O(2)` blocks ``uv_o2`` and ``uu_o2`` use Cartesian plane
restriction, with :math:`2^m` entries per channel and order. The compact
``so2``/RRA block is a different implementation. For the storage conventions,
see :doc:`/concepts/representations`; for the operators see :doc:`/equivariantx`.

.. autofunction:: tace.lightning.convert_basis
