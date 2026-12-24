Product
=======

The product combines features at the **same atom**. It does not gather
another set of neighbors. At order :math:`\nu` a path :math:`p` couples
:math:`\nu` factors to one output irrep:

.. math::

   B_{i,p,c}^{(\nu,L)} =
      [a_{i,c}^{(1)} \otimes \cdots \otimes a_{i,c}^{(\nu)}]_{p,L}.

A symmetric product reuses the same factor. An asymmetric product can
project a different factor for each position.

Under ``model.config.product_basis``, ``type`` selects the contraction and
``correlation`` the maximum order. ``bias`` controls optional scalar biases
in the product independently of the interaction and readout.

Clebsch–Gordan contractions
---------------------------

* ``cgtp`` (fully connected symmetric): recursively couple a repeated input.
  Each order has a linear map that mixes retained paths and channels.
* ``nl_cgtp`` (fully connected asymmetric): ``linear_up`` produces one factor
  per order; ``linear_gate`` produces one invariant scalar per path and hidden
  channel. Ordinary SiLU gates the ordered products before their linear maps.
  For both CGTP types, ``agnostic: false`` selects element-dependent coefficient
  maps at each order; the input and output projections are element-independent.
  The Cartesian counterpart of ``nl_cgtp`` is ``nonlinear_ictd``;
  see :doc:`/guide/conversion`.
* ``symmetric_contraction`` (alias ``mace``): the
  `MACE <https://github.com/ACEsuit/mace>`__ contraction reuses one projected
  factor at every order. Its coefficient table has shape
  ``(elements, paths, hidden_channels)``; ``agnostic: true`` uses one row.
* ``asymmetric_contraction`` (alias ``tace``): a single input projection
  produces independent ordered factors and invariant coefficients of shape
  ``(nodes, paths, hidden_channels)``. The coefficients pass through ordinary
  SiLU and are divided by the path count for their output irrep and order.

The two MACE-path contractions use the same generalized CG paths and Horner
recursion. Neither mixes channels inside the contraction. Set ``l1l2: null``
for both.

Matrix and Gaunt contractions
-----------------------------

The spherical EQX products require ``l1l2: null`` and ``nonlinear: null``:

* ``matrix_symmetric_contraction`` (``mtp``) and ``gaunt_symmetric_contraction``
  (``gtp``) reuse one projected input. Coefficients are element-dependent
  unless ``agnostic: true``.
* ``matrix_asymmetric_contraction`` (``nl_mtp``) and ``gaunt_asymmetric_contraction``
  (``nl_gtp``) project one input per order and generate the coefficients from
  invariant node scalars with scaled SiLU.

Matrix and Gaunt products scale irreps channel by channel, not individual CG
paths. Gaunt couplings vanish when the sum of the three degrees is odd.

Channel width
-------------

``num_hidden_channel`` sets the factor width per irrep, globally or per layer.
With ``null``, it defaults to ``model.config.num_channel``. Only ``cgtp``
skips the input projection when the width is omitted or null; an explicit
width enables it even when it equals the model width.

.. code-block:: yaml

   product_basis:
     type: asymmetric_contraction
     correlation: 3
     num_hidden_channel: 64

The `3BPA examples <https://github.com/xvzemin/tace/tree/main/examples/train/benchmark/3BPA>`__
include spherical and Cartesian nonlinear products.

Operator API
------------

.. autoclass:: tace.models.spherical.prod.FullyConnectedSymmetricContraction
   :no-members:

.. autoclass:: tace.models.spherical.prod.SymmetricContraction
   :no-members:

.. autoclass:: tace.models.spherical.prod.AsymmetricContraction
   :no-members:

.. autoclass:: tace.models.spherical.prod.FullyConnectedAsymmetricContraction
   :no-members:

.. autoclass:: tace.models.cartesian.prod.NonlinearIctdACE
   :no-members:
