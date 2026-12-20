Models
======

A TACE layer alternates two operations. The **interaction** collects
messages from neighbors. The **product** couples those features at each
atom to describe its local environment. TECE also maintains an edge
representation.

.. _model-architecture:

Architecture
------------

For the standard TACE potential, the input consists of atomic numbers,
positions and, for periodic structures, a cell and boundary conditions.
Let :math:`h_i^{(k)}` be the state of atom :math:`i` at layer :math:`k`.
Ignoring residual connections, a layer computes

.. math::

   a_i^{(k)} = \sum_{j\in\mathcal N(i)}
      \mathcal I_k(h_j^{(k)},\mathbf r_{ij}),\qquad
   h_i^{(k+1)} = \mathcal P_k(a_i^{(k)}).

The initial state encodes the element. A scalar :doc:`readout` maps the
resulting node features to atomic energies. The model can add
:doc:`short-range nuclear repulsion <short_range>` and
either :doc:`long-range electrostatics <les>` or :ref:`latent long-range interactions <llr>`.

``tace.models.SphericalTACE`` works in spherical space by default. To work in
Cartesian space, set ``model.config._target_`` to ``tace.models.CartesianTACE``.
For trained weights, see :doc:`/guide/conversion`.

TACE keeps only declared keys in ``model.config``, including nested options.
Missing options use their defaults. Invalid values and conflicting settings
still raise errors.

.. toctree::
   :maxdepth: 1
   :caption: Building blocks

   representations
   embedding
   radial
   inter
   prod
   normalization
   readout
   short_range
   les

.. _learned-multipole-transport:
.. _llr:

Latent long-range interactions (LLR)
------------------------------------

Set ``model.config.long_range.llr.enable`` to ``true`` to apply
``LatentLongRange`` after one or more products. The module uses equivariant
multipole transport for Coulomb and dispersion kernels, separately or
together. It uses the same positions, cell and boundary flags as the
short-range model. No charge labels or additional graph cache are required.

.. code-block:: yaml

   model:
     config:
       long_range:
         llr:
           enable: true
           cutoff_fn: null
           cluster_cutoff: null
           powers: [1]
           layers: [0]
           num_channel: null
           Lmax: null
           correlation: 2

Each entry in ``layers`` selects a zero-based product index.
``linear_up`` maps the product output to one block per degree. A null
``num_channel`` inherits the tensor product width of that interaction,
including an explicit ``atomic_basis.num_hidden_channel``. A null ``Lmax``
uses the model's node degree. The initial element embedding contributes to
scalar channels. ``linear_down`` maps the gated response back to the product
representation. The scalar readouts are summed into ``llr_energy``, the
per-atom contribution to the total energy.

``powers`` is a nonempty list of distinct positive inverse powers.
Use ``[1]`` for the default Coulomb kernel, ``[6]`` for a dispersion
kernel, or ``[1, 6, 8]`` for joint transport. Each power has its own M2L
and same-center responses. The branches share the upward and downward maps.
Their fields are summed and divided by the square root of the number of
powers before each cluster product. There is one energy readout per selected
layer. Changing powers requires training the new responses. The sign and
asymptotic coefficients of the energy are not fixed.

An atom is a ``node``. Each node anchors one ``leaf_cluster`` and each
structure has one ``root_cluster``. In ``MultipoleTree``, the two prefixes of
``*_edge_index`` identify the source and target, respectively. For example,
``node_leaf_cluster_edge_index`` has shape (2, E) and maps nodes to leaf
clusters. The reverse transfer swaps the rows and negates the edge vector.

All five transfers use spherical O(3) Clebsch–Gordan tensor products
(CGTP) independently of the short-range interaction. This block requires
``SphericalTACE``. Following `NEMORA <https://arxiv.org/abs/2610.10776>`_
Eq. (6), for a dimensionless
displacement :math:`u`, write :math:`b=(1+\lVert u\rVert^2)^{-1/2}`.
The filters use the zero-trace factors of ``o3.RegularMultipoleBasis``
and ``o3.IrregularMultipoleBasis``. With the regular solid harmonic
:math:`\mathcal S_\ell`, the regularized filters are

.. math::

   \begin{aligned}
   \mathrm{P2M,\,M2M,\,L2L,\,L2P}:&\quad
      R_\theta^{(\ell)}(\lVert u\rVert)\,\mathcal S_\ell(bu),\\
   \mathrm{M2L}:&\quad
      R_{\theta,p}^{(\ell)}(\lVert u\rVert)\,\mathcal I^{\rm soft}_{\ell,p}(u),
      \qquad \mathcal I^{\rm soft}_{\ell,p}(u)=b^p\,\mathcal S_\ell(b^2u).
   \end{aligned}

:math:`R_\theta` denotes a learned modulation of a sinc basis. The solid
harmonics include the radial dependence absent from the angular harmonic
:math:`Y_\ell`. Each stage has its own modulation, path coefficients
and invariant gates. ``correlation`` specifies the order of the symmetric
contraction on the downward fields.

For :math:`p\ne1`, higher radial orders can have the same angular degree.
The shared regular filters receive :math:`(1-b^2)^s` and these M2L filters
receive :math:`b^{2s}` in addition to the sinc basis, for
:math:`1\le s\le\lfloor L_{\max}/2\rfloor`.

Each node can belong to several leaf clusters. ``cluster_cutoff`` sets the
support radius :math:`h` in angstroms. A null value uses half of
``model.config.cutoff``. For example, a 6 Å short-range cutoff gives
:math:`h=3` Å. A larger support than the short-range cutoff requires a
separate neighbor search for cluster membership.

``llr.cutoff_fn`` selects the membership envelope :math:`f`. A null value
(default) inherits ``radial_basis.cutoff_fn``. To override it, choose
``c2poly``, ``c3poly``, ``cosine`` or ``mollifier``. Both polynomial envelopes use
``radial_basis.polynomial_cutoff``. Deposition and interpolation share
the normalized weights

.. math::

   w_{ia}=\frac{f(\lVert r_i-c_a\rVert;h)}
                     {\sum_b f(\lVert r_i-c_b\rVert;h)}.

The center at particle :math:`i` contributes one to the denominator.
Both transfers differentiate these weights, following the source and
target regularization principle of
`Shamshirgar et al. <https://doi.org/10.1063/1.5122859>`_.
Near-leaf M2L uses all directed neighbor images with a smooth window.
Isolated structures use a common root at the centroid with a smooth
root radius. Local and global Kelvin responses enter the downward pass.

For fully periodic systems, the root carries the spatial average. A
degree-diagonal response uses reciprocal structure factors instead of a
fixed shell of integer cell images (Eq. 30). The half-sphere contains
:math:`0<\lVert k\rVert<2\pi/r_\mathrm{cut}` with window
:math:`K(\lVert k\rVert^2 r_\mathrm{cut}^2/(2\pi)^2)`, where
:math:`K(t)=(1-t)_+^4`.
For :math:`p\ne1` the window is multiplied by the ratio of the Gaussian
spectral integrals :math:`J_p(x)/J_1(x)`, where
:math:`J_p(x)=\int_0^1 t^{(p-5)/2}\exp(-x/t)\,dt` and
:math:`x=\lVert k\rVert^2 r_\mathrm{cut}^2/(2\pi)^2`.
All powers use the same structure factors from
`long-range Fourier message passing <https://arxiv.org/abs/2303.04791>`_.
Replicating a cell multiplies both the structure factors at the original
wavevectors and the volume by the same factor. The additional modes cancel
by translation symmetry. Only the Coulomb branch has a dipolar surface term.
It uses the mean population
of a cutoff sphere as a normalization. This is a learned response, not an electrostatic Ewald
sum. The atom-mode work scales as :math:`O(|P| N N_k)` for a set of powers :math:`P`.

Use isolated structures or fully periodic cells. Do not enable LES
at the same time.

From ``examples/train/benchmark/3BPA``, with the training structures in
``$HOME/dataset/3BPA/train_300K.xyz``, run:

.. code-block:: console

   $ tace-train -cn o3_llr.yaml
   $ tace-train -cn o3_llr.yaml 'model.config.long_range.llr.powers=[1,6,8]'

Training batches carry integer support indices, image shifts and reciprocal
indices. Positions, cells, weights and phases stay in the derivative graph.
Forces and stress differentiate the total energy.

On CUDA, eligible FP32 energy and force training with optional stress
can replay the forward and backward passes with CUDA Graphs. Batches
outside the recorded capacities run directly. CPU execution uses PyTorch.

Dynamic AOTInductor inference packages accept varying support and mode
counts. ML-IAP ghost edges do not provide the global geometry required here.

.. _legacy-blocks:

Legacy model building blocks
----------------------------

Cutoff placement
   Always set ``radial_basis.apply_cutoff: false`` for new models. This applies
   the cutoff to the convolution weights or the final edge message, after the
   radial MLP. With ``true``, only the radial basis is multiplied by the
   cutoff, so a biased MLP can still produce nonzero weights at the cutoff.

Density normalization without a cutoff
   ``atomic_basis.scatter_norm: no_cutoff_density`` retains a development bug
   solely for compatibility with existing models. It omits the cutoff from
   each neighbor's contribution to the learned density, so the normalization
   can jump when a neighbor leaves the cutoff. For new models that use learned
   density normalization, set ``atomic_basis.scatter_norm: density`` and
   ``radial_basis.apply_cutoff: false``. This applies the cutoff to the
   density denominator as well as to the message.

Scale and shift for isolated atoms
   With ``scale_shift.all_atoms: false``, enabled scales and shifts are set to
   zero for a graph with exactly one atom and no edges. This does not affect
   the separate atomic reference energy. Two disconnected atoms in a single
   graph do not trigger the exception, nor does a one-atom periodic cell with
   image edges. For new training, set ``scale_shift.all_atoms: true`` to use
   the same affine map for all atoms, and include isolated-atom energy labels
   consistent with the training data.

Radial rotary attention
   TECE-OAM-RRA-1.0 retains its local :math:`SO(2)` interaction. The radial
   projection supplies a per-head bias :math:`b_h(r)` and phase
   :math:`\theta_h(r)`. The logit is a scaled query–rotated-key dot product
   plus :math:`b_h(r)`: the scale includes a learned per-head temperature,
   while the additive bias already encodes distance even at zero phase.
   Reflection reverses the sign of the rotation angle :math:`m\theta_h(r)`,
   so a general nonzero phase does not preserve local :math:`O(2)`. A real
   scalar multiplier and radial bias do not themselves break reflections.
   For new local :math:`O(2)` models, select ``atomic_basis.type: uv_o2``
   or ``uu_o2``; leave the released model unchanged.
