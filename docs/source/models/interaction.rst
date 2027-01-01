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

Set ``model.config.atomic_basis.type``. In a spherical model the following
implementations preserve the CGTP paths and weights:

.. container:: tace-choices

   CGTP

   ``cgtp``
      Couple features in :doc:`spherical O(3) </equivariantx/api/o3>`.

   ``o2_cgtp``
      Align the local :doc:`O(2) frame </equivariantx/api/o2>` with the bond.

   ``co3``
      Use the ICTD decomposition in :doc:`Cartesian O(3) </equivariantx/api/co3>`.

   ``w6j_cgtp``
      Recouple source and target harmonics with Wigner 6j coefficients.

Use ``tace-convert-cgtp`` to switch implementations. To convert the whole
model, see :doc:`/tutorials/training/conversion`.

.. dropdown:: Wigner 6j and Cartesian operators

   ``w6j_cgtp`` uses the regular solid harmonic addition theorem. Source
   features contract before aggregation and target harmonics afterwards.
   For edge degree :math:`\ell` the scalar weight is :math:`w_{ij}/r_{ij}^{\ell}`.
   Both representations preserve the original output order.

   ICTD uses decomposition. ICTP uses symmetrization and trace subtraction.

Local interactions
------------------

``uv_o2`` and ``uu_o2`` use local :math:`O(2)` linear maps. They cannot
generally reuse CGTP weights. TECE-RRA uses ``so2``. For ``uv_o2_mag``,
see :doc:`/tutorials/extensions/mtace`.

For ``uv_o2``, set ``radial_basis.apply_cutoff: false``. The envelope acts on
the final edge message. ``use_target`` chooses the source alone or both
endpoints (default). ``num_linears`` counts local maps with a gate between
each pair. The default is two. Both settings can vary by layer:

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

``atomic_basis.bias`` and ``radial_basis.bias`` control scalar biases independently.

.. dropdown:: Operator API

   .. autoclass:: tace.models.spherical.interaction.O3CgtpInteraction
      :no-members:

   .. autoclass:: tace.models.spherical.interaction.O3Wigner6jInteraction
      :no-members:

   .. autoclass:: tace.models.spherical.interaction.O2CgtpInteraction
      :no-members:

   .. autoclass:: tace.models.spherical.interaction.O3IctdInteraction
      :no-members:

   .. autoclass:: tace.models.spherical.interaction.UvO2Interaction
      :no-members:

   .. autoclass:: tace.models.spherical.mtace.O2MagneticInteraction
      :no-members:

   .. autoclass:: tace.models.spherical.interaction.UuO2Interaction
      :no-members:

   .. autoclass:: tace.models.spherical.tece_rra.UvSO2Interaction
      :no-members:

   .. autofunction:: tace.checkpoint.convert_cgtp
