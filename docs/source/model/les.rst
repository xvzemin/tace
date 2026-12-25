Long-range interactions
=======================

Select one correction under ``model.config.long_range``. Both are disabled by
default. Both use only the final short-range descriptor, independent of
``readout_emlp.use_alllayer``. The graph energy includes the correction;
``node_energy`` contains only the local contributions.

Spin-resolved polarization
--------------------------

Enable ``model.config.long_range.polar.enable`` for energy models with
``Lmax >= 1``. The last short-range product supplies the descriptor for
:math:`h_0`, the initial multipoles and the Fukui weights. Each spin channel
contains an atomic charge and a dipole. Both polarization
layers use the same :math:`h_0` with independent parameters. Only the corrected
multipoles pass to the next layer, which recomputes the Gaussian fields.

* ``interaction.type: cgtp`` concatenates node features, multipoles and
  Gaussian fields and projects each degree to ``num_channel``.
* ``product.type: nl_cgtp`` projects two factors and scalar gates. SiLU gates
  weight individual channels of each first- and second-order path. Separate
  linear maps project the two orders to the same irreps. A final linear map
  acts on their sum:

  .. math::

     h_{\mathrm{out}} = W_{\mathrm{down}}\bigl(W_1(P_1) + W_2(P_2)\bigr),

  where :math:`P_1` and :math:`P_2` are the gated first- and second-order features.

The layers follow ``resnet.type``, ``resnet.use_first_resnet`` and
``resnet.merge_type`` with identity shortcuts and no layer normalization.
``polar.interaction.bias`` and ``polar.product.bias`` independently control
scalar biases in the two blocks. ``polar.bias`` controls the initial
projections and readouts. All three default to ``true``. Each readout adds
one quarter of its multipole increment and predicts new Fukui weights.

Supply the net charge :math:`Q` in elementary charges as ``total_charge``
and the multiplicity :math:`M=2S+1` as ``total_spin``. Missing charge
means zero; missing or zero multiplicity is treated as :math:`M=1`.
The initial prediction and both updates conserve

.. math::

   \sum_i q_{i,\pm}=\frac{Q\pm(M-1)}{2}.

Signed Fukui weights are normalized per structure and spin channel with
a uniform remainder near cancellation. Atomic charge dipoles are smoothly
limited above 2 e Å towards 4 e Å without changing the spin dipoles.

The field follows the
`MACE-POLAR-2 research model <https://github.com/SunZichen-2004/mace/releases/tag/mace-polar-2-657881785>`__:
the Coulomb kernel for the spin sum and a screened kernel
:math:`\operatorname{erfc}(0.5r)/r` for the spin difference, with :math:`r`
in Å. Both project onto widths 0.5, 0.8, 1.2, 1.5 and 3 Å. Each projection
gives one scalar and one vector per width, for 40 components per atom.
The final field is recomputed after the last update. The local electron
energy uses the final short-range descriptor, initial plus final multipoles
and this field. The electrostatic energy uses the charge projection at
1.5 Å including its self term.

Molecules use analytic real-space derivatives. For molecular batches,
the CUDA backend streams atom pairs during energy and force training.
Three-dimensional periodic cells use individual reciprocal grids.
Mixed batches and higher-order derivatives use PyTorch. Partial periodicity,
edge-only LAMMPS inference and frozen AOTI export are not supported.

Latent Ewald summation
----------------------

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
