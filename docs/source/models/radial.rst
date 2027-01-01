Radial basis and cutoff
=======================

The radial basis sets what distance dependence a convolution can resolve.
The envelope does something different: it makes an edge contribution vanish
at the model cutoff. In particular, a normalized basis is not a replacement
for an envelope on the output of a biased MLP.

For example, use eight shared Bessel modes and apply the envelope after
the radial network:

.. code-block:: yaml

   model:
     config:
       radial_basis:
         radial_basis: j0
         num_radial_basis: 8
         apply_cutoff: false

All edge harmonics use the same cutoff radius, ``model.config.cutoff``.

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
       install the :ref:`optional dependency <install-spb>`;
       ``use_interpolation: true`` selects spline evaluation.
   * - ``gaussian``
     - Set ``num_radial_basis``; there is no eigenvalue spectrum.

``num_radial_basis`` and ``max_eigenvalue`` are alternative selectors.
With neither specified, the Bessel and weighted bases use the eighth
degree-zero eigenvalue rounded up. At 6 Å the default ``jn`` counts through
degree 3 are ``[8, 7, 7, 6]``.

.. dropdown:: 3BPA radial basis examples
   :open:

   These files inherit the :doc:`3BPA configuration </tutorials/configuration/index>`:

   * :download:`examples/train/benchmark/3BPA/o3_jn.yaml <../../../examples/train/benchmark/3BPA/o3_jn.yaml>`
   * :download:`examples/train/benchmark/3BPA/o3_ejn.yaml <../../../examples/train/benchmark/3BPA/o3_ejn.yaml>`
   * :download:`examples/train/benchmark/3BPA/o3_spb.yaml <../../../examples/train/benchmark/3BPA/o3_spb.yaml>`

``radial_basis.distance_transform`` selects the distance passed to the basis:
``null`` uses the physical distance, while ``Agnesi`` and ``Soft`` transform it.
The cutoff envelope and :ref:`short-range attenuation <short-range-attenuation>`
use the physical distance independently.

.. dropdown:: How an eigenvalue threshold selects the modes

   For an ordinary spherical Bessel basis on a ball of radius :math:`R`, the
   Dirichlet eigenvalues are :math:`(z_{\ell k}/R)^2`, where :math:`z_{\ell k}`
   is the :math:`k`-th positive zero of :math:`j_\ell`. With a single threshold
   one retains only the modes below or at it. At larger angular degree this
   generally leaves fewer radial modes. A fixed number of modes per degree is
   a different choice. The normalized fixed-frequency modes are

   .. math::

      B_{\ell k}(r)=\frac{\sqrt{2/R^3}}{|j_{\ell+1}(z_{\ell k})|}
                      j_\ell(z_{\ell k} r/R).

   The ``spb`` basis uses a dimensionless coordinate :math:`x=r/r_0`, with
   :math:`r_0=0.1+0.7(r_{\rm cov,i}+r_{\rm cov,j})` in Å.
   See `SPACE <https://arxiv.org/abs/2610.10830>`__.
   TACE's ``ejn`` variant solves

   .. math::

      -\frac{d}{dx}\!\left(x^2 e^x\frac{du}{dx}\right)
         +\ell(\ell+1)e^x u=\lambda x^2 u,\qquad u(X)=0.

   It takes the numerical graph cutoff in Å as the dimensionless boundary
   :math:`X`. The element pair affects evaluation through :math:`r/r_0`,
   not the shared eigenproblem. At :math:`X=10` the modes agree with the
   tabulated SPACE modes up to eigenfunction sign. The physical envelope is
   still evaluated at :math:`r`. If :math:`X r_0` lies inside the graph cutoff,
   the zero extension is continuous there but need not have a continuous first
   derivative. The same numerical eigenvalue threshold does **not** represent
   the same spectrum in ``jn`` and ``spb``.

For the effect of the envelope on aggregation, see
:ref:`cutoff-scatter`. For earlier checkpoints see :ref:`legacy-blocks`.
