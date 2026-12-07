Interaction
===========

Choose ``model.config.atomic_basis.type``. ``cgtp`` uses spherical :math:`O(3)`
Clebsch–Gordan products. ``o2_cgtp`` and ``co3`` implement the same
couplings in an edge-aligned or Cartesian convolution, respectively;
the rest of the spherical model need not change. To switch these equivalent
implementations use ``tace-convert-cgtp``. To convert the **whole** model,
use :doc:`/guide/conversion`.

``uv_o2`` and ``uu_o2`` instead select local :math:`O(2)` linear
interactions; they are not general replacements that preserve the weights of
a CGTP layer. ``so2`` is the TECE-RRA interaction. For ``uv_o2_mag`` or
``w6j_mag`` see :doc:`/guide/mTACE`. ``atomic_basis.bias`` controls optional
scalar biases; ``radial_basis.bias`` is independent.

``atomic_basis.num_hidden_channel`` sets the multiplicity per irrep before
gather. After scatter, the node projection restores ``model.config.num_channel``.
Specify a positive integer or one value per layer. A ``null`` entry uses the
model width.

.. _radial-mlp:

Radial weights
--------------

``model.config.mlp_type`` selects ``mlp_v1`` or ``mlp_v2``.
In ``radial_basis``, set ``hidden`` for the radial MLP and ``mlp_norm`` to
``identity``, ``layer_norm``, ``rms_norm``, or ``null`` for the module default.
New configurations should use ``apply_cutoff: false`` so the envelope acts
after the radial MLP.

.. list-table::
   :header-rows: 1

   * - ``radial_basis.radial_basis``
     - Mode selection
   * - ``j0`` (alias ``bessel``), fixed order such as ``j2``
     - One order for every path. Set a mode count or ``max_eigenvalue``.
   * - ``jn``
     - Order follows the edge harmonic degree. Set a count for each degree
       or a common ``max_eigenvalue``.
   * - ``spb``, ``ejn``
     - Element-pair-scaled, degree-specific radial modes. For ``spb``
       install the :doc:`optional dependency </install/install>`;
       ``use_interpolation: true`` selects spline evaluation.
   * - ``gaussian``
     - Set ``num_radial_basis``; there is no eigenvalue spectrum.

``num_radial_basis`` and ``max_eigenvalue`` are alternative selectors.
With neither specified, the Bessel and weighted bases use the eighth
degree-zero eigenvalue rounded up. At 6 Å the default ``jn`` counts through
degree 3 are ``[8, 7, 7, 6]``. See :doc:`/concepts/radial` and the
`3BPA basis examples <https://github.com/xvzemin/tace/tree/main/examples/train/benchmark/3BPA>`__.
For CGTP and its Cartesian or aligned equivalents, ``distance_transform:
Attenuation`` multiplies the complete convolution weights by a scalar
distance-dependent factor; the default is ``null``.

Aggregation and residuals
-------------------------

Set ``atomic_basis.scatter_norm: cutoff`` with ``radial_basis.apply_cutoff:
false`` for cutoff-weighted aggregation. ``layer_norm.pre_norm_type`` and
``layer_norm.final_norm_type`` accept ``null``, ``merge_layer_norm`` or
``merge_rms_norm``. Set ``layer_norm.eps`` to a positive constant to override
the epsilon of both enabled norms. The default, ``null``, keeps each module's
own epsilon. This setting does not change scalar MLP normalization.

Operator API
------------

.. autoclass:: tace.models.spherical.inter.O3CgtpInteraction
   :no-members:

.. autoclass:: tace.models.spherical.inter.O2CgtpInteraction
   :no-members:

.. autoclass:: tace.models.spherical.inter.O3IctdInteraction
   :no-members:

.. autoclass:: tace.models.spherical.inter.UvO2Interaction
   :no-members:

.. autoclass:: tace.models.spherical.mtace.O2MagneticInteraction
   :no-members:

.. autoclass:: tace.models.spherical.inter.UuO2Interaction
   :no-members:

.. autoclass:: tace.models.spherical.tece_oam_rra.UvSO2Interaction
   :no-members:

.. autofunction:: tace.lightning.convert_cgtp
