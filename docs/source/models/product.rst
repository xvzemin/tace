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

.. container:: tace-choices

   Product

   ``cgtp``
      Reuse one input and mix paths and channels at each order.

   ``nl_cgtp``
      Project a different factor per order and gate each path and channel.

   ``mace``
      Reuse one projected factor with a coefficient table.

   ``tace``
      Generate ordered factors and coefficients from node features.

For ``cgtp`` and ``nl_cgtp``, ``agnostic: false`` makes per-order maps
element-dependent. Input and output projections stay element-independent.
The Cartesian counterpart of ``nl_cgtp`` is ``nonlinear_ictd``.

.. dropdown:: Path weights and gates

   In ``nl_cgtp``, ``linear_up`` supplies the factors and ``linear_gate``
   supplies one SiLU gate per path and hidden channel.

   ``mace`` (``symmetric_contraction``) uses coefficients of shape
   ``(elements, paths, hidden_channels)``, with one row for ``agnostic: true``.
   ``tace`` (``asymmetric_contraction``) produces coefficients of shape
   ``(nodes, paths, hidden_channels)``, applies SiLU and divides by the
   path count for the output irrep and order.

   Both use the same `MACE <https://github.com/ACEsuit/mace>`__ paths and
   Horner recursion without channel mixing. Set ``l1l2: null``.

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

For 3BPA, see :download:`examples/train/benchmark/3BPA/o3_nl_cgtp.yaml <../../../examples/train/benchmark/3BPA/o3_nl_cgtp.yaml>`
for the nonlinear product and :download:`examples/train/benchmark/3BPA/co3.yaml <../../../examples/train/benchmark/3BPA/co3.yaml>`
for the Cartesian model. Both inherit the :doc:`3BPA configuration </tutorials/configuration/index>`.

.. dropdown:: Operator API

   .. autoclass:: tace.models.spherical.product.FullyConnectedSymmetricContraction
      :no-members:

   .. autoclass:: tace.models.spherical.product.SymmetricContraction
      :no-members:

   .. autoclass:: tace.models.spherical.product.AsymmetricContraction
      :no-members:

   .. autoclass:: tace.models.spherical.product.FullyConnectedAsymmetricContraction
      :no-members:

   .. autoclass:: tace.models.cartesian.product.NonlinearIctdACE
      :no-members:
