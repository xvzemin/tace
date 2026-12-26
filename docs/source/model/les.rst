Long-range interactions
=======================

Choose at most one long-range model under ``model.config.long_range``.
Both are disabled by default. Both use the final short-range descriptor,
independent of ``readout_emlp.use_alllayer``.

Latent inverse-power interactions
---------------------------------

Enable ``llr.enable`` to exchange fields between all atomic centers in each
isolated molecule or to sum their periodic images in a 3D crystal.
LLR inherits ``num_channel``, the node degree ``Lmax`` and the maximum
expansion order ``lmax``. It adds a learned correction to ``node_energy``.

.. code-block:: yaml

   long_range:
     llr:
       enable: true
       powers: [1.0, 6.0]
       cluster_cutoff: null
       num_updates: 1

Each center uses the neighbors within ``cluster_cutoff`` (in angstrom,
default: the short-range cutoff). This radius limits the source expansion,
not the range of the field. The source includes the center itself.
The linear input projection combines the final descriptor with the initial
element embedding so that an atom with no neighbors still has a source.

For OMol structures, supply the net ``total_charge`` and spin multiplicity
``total_spin`` per molecule. Missing charge means zero, while zero multiplicity
means unknown and one means a singlet. For each known total :math:`T` (charge
or multiplicity minus one), LLR corrects the predicted scalar sources by

.. math::

   z_i \leftarrow z_i + \frac{T-\sum_j z_j}{N}.

The corrected scalars and a flag for known multiplicity condition the latent
features. For unknown multiplicity the spin contribution is zero. The
constraints apply to the two conditioning scalars, not to every learned
channel or to a separate atomic charge readout.

Let :math:`\alpha=3/r_\mathrm{cluster}` and measure displacements in units
of :math:`1/\alpha`. For each :math:`n=\ell+2s\leq` ``lmax``, the regular
basis is :math:`d^{2s}\mathcal S_\ell(\mathbf d)`, where
:math:`\mathcal S_\ell(\mathbf d)=d^\ell Y_\ell(\hat{\mathbf d})` and
:math:`Y_\ell` has unit norm. A tensor product couples the projected nodes
to this basis. LLR sums with a smooth cutoff, divides by the root sum of
squared cutoff weights, then applies RMS normalization and a linear map.
All requested powers share these moments.

For each positive power :math:`p` the second tensor product propagates
the moments using

.. math::

   A_{\ell s}^{(p)}
   \frac{\mathcal S_\ell(\mathbf R)}{R^{2\nu}}P(\nu,R^2),
   \qquad \nu=\frac p2+\ell+s,\qquad
   A_{\ell s}^{(p)}=(2\ell+1)
   \frac{(p/2)_{\ell+s}((p-1)/2)_s}{(3/2)_{\ell+s}\,s!}.

Here :math:`(a)_s` is a rising factorial and :math:`P` is the regularized
lower incomplete gamma function. The Gaussian split keeps the kernel finite
at overlap and preserves its inverse-power tail. Only :math:`s=0` contributes
for :math:`p=1`. Each coupling path and channel has an independent learned
weight shared across magnetic components. The invariant contraction of source
and field is read out once, using the selected fidelity. With
``num_updates: 2`` the first field also updates the sources by a normalized
linear response before the final exchange. This is a finite iteration, not
a self-consistent electrostatic solve.

The periodic calculation sums the smooth kernel using each cell's reciprocal
lattice and structure factors. It removes the central self term but keeps
self images. Scalar modes with :math:`p+2s\leq3` use zero mean (a uniform
compensating background); finite scalar zero modes are retained. This is
not the unregularized lattice sum of point sources. Partial periodicity,
edge-only energy derivatives and frozen AOTI export are not supported.

For single-head FP32 molecular training with EQX, ``TACE_EXECUTION=auto``
can capture CGTP interactions, nonlinear CGTP products, LLR, forces,
the energy-per-atom MAE and force L2 MAE, and parameter gradients in a
CUDA graph. The cluster cutoff must not exceed the short-range cutoff.
Graph preparation, distributed reductions and the optimizer stay outside
the capture. Periodic batches and validation use the ordinary CUDA path.
Isolated atoms from molecular sources are nonperiodic and carry no stress
label.

Latent Ewald summation
----------------------

Enable ``les.enable`` to add the LES correction to the graph energy.
For LES, ``node_energy`` contains only local contributions.

TACE-LES uses a native latent multipole Ewald solver to augment a local energy. See the
`Latent Ewald summation paper <https://www.nature.com/articles/s41524-025-01577-7>`__
and the `LES implementation <https://github.com/ChengUCB/les>`__.
The equations follow the
`LES theory <https://les.readthedocs.io/en/latest/theory.html>`__.
For a training example, see :doc:`/guide/les`.

The problem
-----------

A short-range MLIP writes the energy as a sum of local atomic contributions
inside a cutoff,

.. math::

   E^{\mathrm{sr}}=\sum_{i=1}^{N}E_i,

with :math:`r_c` typically around 5 to 6 Angstrom. Electrostatics does not fit
in that form: a Coulomb interaction decays as :math:`1/r`.

The idea
--------

LES splits the energy in two,

.. math::

   E=E^{\mathrm{sr}}+E^{\mathrm{lr}},

and builds :math:`E^{\mathrm{lr}}` from a **latent atomic charge**
:math:`q_i^{\mathrm{les}}` or other latent quantities, predicted by a small
network from the same local invariant features the model already uses for
:math:`E_i`.

Two design principles make this work, and they are the whole method:

#. **Use a Coulomb functional form with environment-dependent charges.** The
   physics is in the functional form, so the asymptotics are right by
   construction and the charge stays interpretable.
#. **Do not train on DFT partial charges.** There is no unique mapping from an
   electron density to atomic charges, so fitting one choice fixes an
   arbitrary electrostatic description and is not necessary.

Nothing supervises :math:`q_i^{\mathrm{les}}`. The only training signal is the
total energy and the forces, and the charges are whatever makes those come
out right. This is why they are called *latent*.

They are not arbitrary, either. Because :math:`E^{\mathrm{lr}}` depends on
them only through a physical functional form--the Ewald sum of a smeared
charge distribution--fitting energies and forces constrains them to behave
like real charges. In practice they can recover physical response quantities
that never appeared as training labels, including molecular dipoles, Born
effective charges, IR spectra, and ionic conductivities.

Coulomb interactions between atomic charges are screened by the fast
electronic background, described as a homogeneous dielectric medium with
relative permittivity :math:`\varepsilon_e`. Learning from forces absorbs that
screening automatically, so the learned quantities are *scaled* physical
ones,

.. math::

   q_i^{\mathrm{les}}=\frac{q_i}{\sqrt{\varepsilon_e}},\qquad
   \boldsymbol u_i^{\mathrm{les}}
   =\frac{\boldsymbol u_i}{\sqrt{\varepsilon_e}},\qquad
   \boldsymbol Q_i^{\mathrm{les}}
   =\frac{\boldsymbol Q_i}{\sqrt{\varepsilon_e}}.

Only the vacuum permittivity enters the Ewald sum. Consequently,
:math:`\varepsilon_e` does not have to be considered while training or
predicting energies and forces. It appears only when recovering unscaled
physical quantities such as BECs and polarizabilities:

* :math:`\varepsilon_e=1` for a system in vacuum, such as an isolated
  molecule;
* :math:`\varepsilon_e=\varepsilon_\infty` for a homogeneous bulk system with
  no induced-dipole term;
* :math:`\varepsilon_e=\varepsilon_\infty/(1+\chi^{\mathrm{les}})` when induced
  dipoles are included, since they contribute their own susceptibility
  :math:`\chi^{\mathrm{les}}=\sum_i\alpha_i^{\mathrm{les}}/(\varepsilon_0V)`.

The Ewald sum
-------------

Each latent charge is smeared into a Gaussian of width :math:`\sigma`, usually
about 1 Angstrom. That single choice makes both calculation paths finite.

**Isolated systems** are summed pairwise in real space, where the smeared
charges replace the bare :math:`1/r` with an error function:

.. math::

   E^{\mathrm{lr}}
   =\frac{1}{2}\frac{1}{4\pi\varepsilon_0}
    \sum_{i=1}^{N}\sum_{j=1}^{N}
    \left[1-\varphi(r_{ij})\right]
    \frac{q_i^{\mathrm{les}}q_j^{\mathrm{les}}}{r_{ij}},
   \qquad
   \varphi(r)=\operatorname{erfc}\!\left(
      \frac{r}{\sqrt{2}\sigma}
   \right).

At short range the kernel tends to a constant rather than diverging: Gaussian
overlap removes the singularity. The long-range term is therefore smooth and
weak exactly where the short-range model is already accurate, so the two do
not compete for the same physics.

**Periodic systems** are summed in reciprocal space:

.. math::

   E^{\mathrm{lr}}
   =\frac{1}{2\varepsilon_0V}
    \sum_{0<k<k_c}
    \frac{e^{-\sigma^2k^2/2}}{k^2}
    \left|S(\boldsymbol k)\right|^2,
   \qquad
   S(\boldsymbol k)
   =\sum_{i=1}^{N}q_i^{\mathrm{les}}
    e^{i\boldsymbol k\cdot\boldsymbol r_i}.

The Gaussian factor :math:`e^{-\sigma^2k^2/2}` suppresses large
:math:`k`. A finite number of terms can therefore reach any desired numerical
tolerance. ``dl`` sets :math:`k_c=2\pi/\mathtt{dl}`; the default
``dl: 2.0`` Angstrom corresponds to :math:`k_c=\pi` inverse Angstrom.

Charge neutrality is not imposed. For a neutral system the learned charges
usually sum close to zero, and a residual is absorbed as a uniform background
under the tinfoil boundary condition implicit in the reciprocal-space sum.

``remove_self_interaction`` subtracts each charge's interaction with its own
Gaussian, which is an artefact of the smearing rather than physical
interaction energy.

Multipoles and polarization response
------------------------------------

A single scalar per atom is the leading term of a multipole expansion of the
atomic charge density. The extension adds the next orders and a linear
response, all still learned from energies and forces alone.

**Fixed multipoles.** Latent dipoles :math:`\boldsymbol u_i^{\mathrm{les}}`
(an equivariant ``1o`` vector) and traceless quadrupoles
:math:`\boldsymbol Q_i^{\mathrm{les}}` (``2e``) enter the same Ewald machinery
through the structure factor:

.. math::

   S(\boldsymbol k)
   =\sum_{i=1}^{N}\left(
       q_i^{\mathrm{les}}
       +i\boldsymbol k\cdot\boldsymbol u_i^{\mathrm{les}}
       -\frac{1}{2}\boldsymbol k\cdot
        \boldsymbol Q_i^{\mathrm{les}}\cdot\boldsymbol k
     \right)e^{i\boldsymbol k\cdot\boldsymbol r_i}.

Each successive order decays with one additional factor of :math:`1/r`, so
the expansion is truncated at the dipole or quadrupole level.

**Induced response.** Instead of a global charge-equilibration solve, the
residual non-local effects are captured by *non-self-consistent* linear
response. The induced terms respond once to the field of the fixed
multipoles, not to each other. With inverse hardness :math:`\kappa_i` and
polarizability :math:`\boldsymbol\alpha_i`,

.. math::

   \Delta q_i=-\kappa_i\Phi(\boldsymbol r_i),\qquad
   U_i^{\mathrm{iq}}
   =-\frac{1}{2}\kappa_i\Phi^2(\boldsymbol r_i),

.. math::

   \Delta\boldsymbol u_i
   =\boldsymbol\alpha_i\cdot\boldsymbol E(\boldsymbol r_i),\qquad
   U_i^{\mathrm{iu}}
   =-\frac{1}{2}\boldsymbol E(\boldsymbol r_i)\cdot
     \boldsymbol\alpha_i\cdot\boldsymbol E(\boldsymbol r_i).

The total energy is assembled as

.. math::

   U=U^{\mathrm{sr}}+U^{\mathrm{elec}}
     +\sum_iU_i^{\mathrm{iq}}+\sum_iU_i^{\mathrm{iu}}.

Born effective charges: theory
------------------------------

The polarization of a configuration follows from the latent variables,

.. math::

   \boldsymbol P
   =\sum_i(q_i+\Delta q_i)\boldsymbol r_i
    +\sum_i(\boldsymbol u_i+\Delta\boldsymbol u_i),

and the Born effective charge tensor is its derivative with respect to an
atomic position:

.. math::

   Z^*_{i\alpha\beta}
   =\frac{\partial P_\alpha}{\partial r_{i\beta}}.

Since the latent variables are differentiable functions of every position,
autograd gives this directly without finite differences or an additional
training target. For a homogeneous periodic system the charge part is taken
in the :math:`k\rightarrow0` limit,

.. math::

   Z^*_{i\alpha\beta}
   =\frac{\partial P^u_\alpha}{\partial r_{i\beta}}
    +\lim_{k\rightarrow0}\operatorname{Re}\left[
       e^{-ikr_{i\alpha}}
       \frac{\partial P^q_\alpha(k)}{\partial r_{i\beta}}
     \right],
   \qquad
   P^q_\alpha(k)
   =\sum_i\frac{\sqrt{\varepsilon_\infty}
                    q_i^{\mathrm{les}}}{ik}
             e^{ikr_{i\alpha}}.

Here :math:`\varepsilon_\infty` is set by ``epsilon_factor``. It is
:math:`\varepsilon_\infty`, not :math:`\varepsilon_e`: without induced
dipoles the two coincide; with induced dipoles,
:math:`\varepsilon_e` follows from the susceptibility relation above.

.. warning::

   The periodic expression requires one high-frequency permittivity
   :math:`\varepsilon_\infty` for a homogeneous bulk material. For a
   heterogeneous interface containing materials with different
   :math:`\varepsilon_\infty`, choosing one value is not well defined. Extending
   LES-based BEC extraction to such systems remains an open problem.

Cost and limitations
--------------------

At typical upstream settings the long-range reciprocal sum is designed to be
a small fraction of the short-range message-passing cost.

Two limitations are important:

* The charges come from **local** features, so there is no explicit mechanism
  for genuinely long-range charge transfer through mobile carriers, such as
  induced surface charge on a macroscopic metal electrode. Coupling to an
  explicit metallic-boundary model is the current remedy.
* Forces are autograd derivatives of a **global** energy. Distributing force
  evaluation across GPUs or MPI ranks is therefore not straightforward.

.. _les-solver:

Solver API
----------

.. autoclass:: tace.models.les.LatentMultipoleEwald
   :members: forward
