Interaction
===========

For a Clebsch–Gordan tensor product (CGTP), one coupling path sends a
feature of degree :math:`\ell_1` from atom :math:`j` to degree :math:`L`
at atom :math:`i`:

.. math::

   a^{(L)}_{i,c} = \sum_{j\in\mathcal N(i)}
     w_{ij,c}^{\ell_1\ell_2L}
     \left[h^{(\ell_1)}_{j,c}\otimes
     Y_{\ell_2}(\widehat{\mathbf r}_{ij})\right]_{L}.

Here :math:`c` is a channel after the input projection. The output
projection combines the retained paths after aggregation. See
:doc:`radial` for the edge weights and :doc:`normalization` for the
aggregation scale.

Convolution types
-----------------

In ``SphericalTACE``, ``model.config.atomic_basis.type`` selects how to
evaluate the same Clebsch–Gordan couplings: ``cgtp`` uses
:doc:`/equivariantx/api/o3`, ``o2_cgtp`` uses :doc:`/equivariantx/api/o2`
in a bond-aligned frame, and ``co3`` uses :doc:`/equivariantx/api/co3`.
``w6j_cgtp`` uses the regular solid harmonic addition theorem and Wigner-6j
recoupling. It contracts the source features before aggregation and the
target harmonics afterwards. A path of edge degree :math:`\ell` uses
:math:`w_{ij}/r_{ij}^{\ell}` as its scalar edge weight. Both spherical and
Cartesian models retain the original paths, weights and output ordering.
To switch these equivalent implementations use ``tace-convert-cgtp``. To convert the **whole** model,
use :doc:`/guide/conversion`.

``uv_o2`` and ``uu_o2`` instead select local :math:`O(2)` linear
interactions; they are not general replacements that preserve the weights of
a CGTP layer. ``so2`` is the TECE-RRA interaction. For ``uv_o2_mag``
see :doc:`/guide/mTACE`. ``atomic_basis.bias`` controls optional
scalar biases; ``radial_basis.bias`` is independent.

For ``uv_o2``, set ``radial_basis.apply_cutoff: false``. The envelope multiplies
the final edge message. ``atomic_basis.use_target`` selects source features
alone (``false``) or target and source features concatenated within each local
irrep (``true``, default). ``atomic_basis.num_linears`` counts local channel
maps. One map applies no edge gate. The default of two applies Linear, Gate,
Linear. With more maps, a Gate separates every consecutive pair. Both
settings accept one value or a list with one entry per interaction.

.. code-block:: yaml

   model:
     config:
       num_layers: 2
       radial_basis:
         apply_cutoff: false
       atomic_basis:
         type: uv_o2
         use_target: [false, true]
         num_linears: [1, 3]
         edge_nonlinear: [null, gate]

``atomic_basis.num_hidden_channel`` sets the multiplicity per irrep before
gather. After scatter, the node projection restores ``model.config.num_channel``.
Specify a positive integer or one value per layer. A ``null`` entry uses the
model width.

In EQX, the :doc:`Cartesian operators </equivariantx/api/co3>` include
ICTD (decomposition) and ICTP (symmetrization and trace subtraction).
The spherical TACE option ``co3`` uses ICTD.

.. code-block:: yaml

   model:
     config:
       atomic_basis:
         type: cgtp
         num_hidden_channel: 64

Operator API
------------

.. autoclass:: tace.models.spherical.inter.O3CgtpInteraction
   :no-members:

.. autoclass:: tace.models.spherical.inter.O3Wigner6jInteraction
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

.. autofunction:: tace.checkpoint.convert_cgtp
