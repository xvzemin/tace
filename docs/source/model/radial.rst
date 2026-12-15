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

Interaction cutoff
------------------

Set ``atomic_basis.cutoff`` to a list of ``[radius, lmax]`` pairs for
``cgtp``, ``co3`` or ``o2_cgtp``. Each radius in Å is the upper endpoint
of an interval. The first interval starts at zero. Radii must increase
strictly and end at ``model.config.cutoff``. The degrees must decrease
strictly from ``model.config.lmax`` and stay at least 1. Degrees may be
skipped. The default ``null`` uses the model cutoff for every degree.

.. code-block:: yaml

   model:
     config:
       cutoff: 10.0
       lmax: 6
       radial_basis:
         apply_cutoff: false
       atomic_basis:
         type: cgtp
         cutoff: [[4.0, 6], [4.5, 5], [5.0, 4], [5.5, 3], [6.0, 2], [10.0, 1]]

All layers share one neighbor list and radial basis at 10 Å. Each edge
harmonic uses the configured envelope at the last radius that includes
its degree. For example, degree 6 vanishes at 4 Å and degrees 0 and 1
vanish at 10 Å. The node degree ``Lmax`` is unchanged.
Multiple intervals require ``radial_basis.apply_cutoff: false``.
With ``scatter_norm: cutoff``, each degree uses its own envelope in the
normalization. The learned density uses the global cutoff.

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
degree 3 are ``[8, 7, 7, 6]``. See the
`3BPA basis examples <https://github.com/xvzemin/tace/tree/main/examples/train/benchmark/3BPA>`__.
``radial_basis.distance_transform`` selects the distance passed to the basis:
``null`` uses the physical distance, while ``Agnesi`` and ``Soft`` transform it.
The cutoff envelope and :ref:`short-range attenuation <short-range-attenuation>`
use the physical distance independently.

What an eigenvalue threshold means
----------------------------------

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
