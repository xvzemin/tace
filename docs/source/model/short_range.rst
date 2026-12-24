Short-range interactions
========================

At small separations, **ZBL** adds repulsion to the energy, while
**attenuation** reduces the learned message between neighboring atoms.
They can be used independently or together.

For a CGTP model, the following settings enable both:

.. code-block:: yaml

   model:
     config:
       short_range:
         attenuation:
           enable: true
         zbl:
           enable: true
           cutoff_fn: c2taylor

ZBL repulsion
-------------

The `Ziegler–Biersack–Littmark potential <https://www.srim.org/SRIM%20Book%20%28Review%20Pages%29.htm>`__
uses the physical separation :math:`r` in Å and atomic numbers
:math:`Z_i,Z_j`. Before truncation, the energy in eV is

.. math::

   V_{ij}(r) = \frac{14.3996\,Z_i Z_j}{r}
      \sum_{k=1}^{4} c_k \exp\!\left(-b_k r/a_{ij}\right),
   \qquad
   a_{ij} = \frac{0.529\,\alpha}{Z_i^\gamma+Z_j^\gamma}.

``short_range.zbl.type: null`` retains the TACE screening coefficients.
Set ``type: lammps`` to use the LAMMPS screening coefficients instead.
With ``trainable: true``, only :math:`\gamma` and :math:`\alpha` are learned.

The repulsion vanishes at :math:`R_{ij}=R_i^{\rm cov}+R_j^{\rm cov}`.
``special.covalent_radii`` selects the radius table (``ase`` or ``pyykko``)
and its scale. For example, with unscaled Pyykkö radii the C–C repulsion
vanishes at 1.50 Å even when the graph cutoff is 6 Å.

* ``short_range.zbl.cutoff_fn: null`` applies the :doc:`radial envelope <radial>`
  at :math:`R_{ij}` instead of the graph cutoff.
* ``c2taylor`` and ``c3taylor`` subtract the second- or third-order Taylor
  polynomial of :math:`V_{ij}` about :math:`R_{ij}`. The energy and its
  derivatives through that order vanish at the boundary.

Each atom receives half the repulsion from each neighbor. With
``scale_shift.scale_zbl: true``, TACE adds this contribution before applying
the :doc:`readout` scale and shift. With ``false``, it adds ZBL afterwards.

.. _short-range-attenuation:

Short-range attenuation
-----------------------

Set ``short_range.attenuation.enable: true`` to multiply all convolution
weights on an edge by the same factor. Each layer must use ``cgtp``, ``co3``
or ``o2_cgtp``. A direct Hessian head also requires a ``cgtp`` pair
interaction and shares the same learned exponents.

With :math:`t=r/R_{ij}` and learned exponents :math:`p,q>1`,

.. math::

   W_{ij}' = g(t) W_{ij}, \qquad
   g(t) = \frac{a}{a+t^{-p}+t^{-q}}, \qquad
   a = \frac{2(2pq-p-q)}{p(p+1)+q(q+1)}.

The factor tends to zero as the atoms approach each other.
Here :math:`R_{ij}` sets the inflection point, not a cutoff. Attenuation
uses the physical distance even when the :doc:`radial basis <radial>`
uses a transformed distance. It does not rescale ZBL or the scatter
normalization denominator.
