Radial resolution and cutoff normalization
==========================================

The radial basis sets what distance dependence a convolution can resolve.
The envelope does something different: it makes an edge contribution vanish
at the model cutoff. In particular, a normalized basis is not a replacement
for an envelope on the output of a biased MLP.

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

For ``spb`` the `SPACE paper <https://arxiv.org/abs/2610.10830>`__ uses a
weighted basis in a dimensionless coordinate :math:`x=r/r_0`. Here
:math:`r_0=0.1+0.7(r_{\rm cov,i}+r_{\rm cov,j})` in Å.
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

A neighbor leaving the cutoff
-----------------------------

For each edge :math:`e` arriving at atom :math:`i`, cutoff scatter
normalization uses the effective weight

.. math::

   \widetilde c_e=\frac{c_e}{\sqrt{1+\sum_{b\ne e,\, b\to i}c_b^2}}.

A lone edge keeps its envelope. A disappearing neighbor's contribution to
other edges' denominators also tends to zero. Counting neighbors without an
envelope does not have that property. See :doc:`/model/inter` for the YAML
options and :doc:`/model/model` for legacy cutoff behavior.
