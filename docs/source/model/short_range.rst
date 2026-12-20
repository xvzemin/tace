Short-range interactions
========================

At small separations, **ZBL** or **NLH** adds repulsion to the energy, while
**attenuation** reduces the learned message between neighboring atoms.
Enable at most one repulsive potential. Attenuation is independent of this choice.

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

NLH repulsion
-------------

The DPA-4.5 NLH potential uses four fixed exponential terms per element pair.
To reproduce its repulsion, set the shared Pyykkö radius scale to 1.1:

.. code-block:: yaml

   model:
     config:
       special:
         covalent_radii: {type: pyykko, scale: 1.1}
       short_range:
         nlh: {enable: true, type: dpa4.5}

TACE bundles the `DeePMD-kit coefficient table <https://github.com/deepmodeling/deepmd-kit/blob/v3.2.1/deepmd/dpmodel/atomic_model/nlh_coefficients.npz>`__
derived from the `Nordlund–Lehtola–Hobler data <https://doi.org/10.5281/zenodo.14172633>`__.
For each pair, TACE subtracts the cubic Taylor polynomial at :math:`R_{ij}`
and sets the potential to zero beyond it. The energy and its first three
derivatives vanish at the cutoff. The graph cutoff must exceed every
:math:`R_{ij}` in the model's element table.

Each atom receives half the pair energy after the readout scale and shift.
``scale_shift.scale_zbl`` does not affect NLH.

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
uses a transformed distance. It does not rescale ZBL, NLH or the scatter
normalization denominator.
