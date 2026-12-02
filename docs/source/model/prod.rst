Product
=======

Under ``model.config.product_basis``, ``type`` selects the contraction and
``correlation`` the maximum order. ``bias`` controls optional scalar biases
in the product independently of the interaction and readout.

* ``cgtp``: channelwise tensor products with channel mixing between orders.
* ``symmetric_contraction`` (alias ``mace``): the
  `MACE <https://github.com/ACEsuit/mace>`__ symmetric contraction with
  element-dependent coefficients. Set ``l1l2: null``;
  explicit MACE path selection is not supported.
* ``asymmetric_contraction`` (aliases ``tace``, ``nl_cgtp``): two independently
  projected CG product chains using the same paths.
  The invariant scalars from all orders of the second chain pass through a linear
  map and scaled SiLU to gate the first chain per path and channel. The matching
  Cartesian block is ``nonlinear_ictd``; see :doc:`/guide/conversion`.

``num_hidden_channel`` sets the contraction width per irrep. For ``cgtp`` and
``symmetric_contraction``, ``null`` skips the input linear map. An explicit
width enables it even when equal to ``model.config.num_channel``. The output
linear map restores the model width.

For ``asymmetric_contraction`` and ``nonlinear_ictd``, the input linear map
always projects both branches. ``num_gate_channel`` sets the width of the
invariant-producing branch, not the number of output gates. It defaults to
the contraction width. Both options accept a positive integer, ``null``, or
one value per layer.

.. code-block:: yaml

   product_basis:
     type: asymmetric_contraction
     num_hidden_channel: 64
     num_gate_channel: 8

The `3BPA examples <https://github.com/xvzemin/tace/tree/main/example/train/benchmark/3BPA>`__
include spherical and Cartesian nonlinear products.

.. autoclass:: tace.models.spherical.prod.CgtpACE
   :no-members:

.. autoclass:: tace.models.spherical.prod.SymmetricContraction
   :no-members:

.. autoclass:: tace.models.spherical.prod.AsymmetricContraction
   :no-members:

.. autoclass:: tace.models.cartesian.prod.NonlinearIctdACE
   :no-members:
