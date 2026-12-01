Product
=======

Under ``model.config.product_basis``, ``type`` selects the contraction and
``correlation`` the maximum order. ``bias`` controls optional scalar biases
in the product independently of the interaction and readout.

* ``cgtp``: channelwise tensor products with channel mixing between orders.
* ``mace``: the `MACE <https://github.com/ACEsuit/mace>`__ symmetric
  contraction with element-dependent coefficients. Set ``l1l2: null``;
  explicit MACE path selection is not supported.
* ``nl_cgtp``: invariant, node-dependent nonlinear coefficients. The matching
  native Cartesian block is ``nonlinear_ictd``; see :doc:`/guide/conversion`.
* ``tace``: contraction of separately projected factors with invariant path
  coefficients in the spherical model.

The `3BPA examples <https://github.com/xvzemin/tace/tree/main/example/train/benchmark/3BPA>`__
include spherical and Cartesian nonlinear products.

.. autoclass:: tace.models.spherical.prod.CgtpACE
   :no-members:

.. autoclass:: tace.models.spherical.prod.MaceACE
   :no-members:

.. autoclass:: tace.models.spherical.prod.NonlinearCgtpACE
   :no-members:

.. autoclass:: tace.models.cartesian.prod.NonlinearIctdACE
   :no-members:

.. autoclass:: tace.models.spherical.prod.TaceACE
   :no-members:
