Normalization
=============

An interaction aggregates messages from neighboring atoms. Scatter
normalization controls the scale of that sum. Feature normalization acts
on each atom's representation, independently of other atoms in the batch.

Scatter normalization
---------------------

Set ``model.config.atomic_basis.scatter_norm`` to ``avg_num_neighbors``
or ``sqrt_avg_num_neighbors`` to divide the sum by the mean neighbor
count or its square root. The mean is a training statistic. With ``null``
there is no division. The ``density`` option learns a local denominator.

.. _cutoff-scatter:

Cutoff normalization
~~~~~~~~~~~~~~~~~~~~

Use ``scatter_norm: cutoff`` with ``radial_basis.apply_cutoff: false``.
Let :math:`c_e` be the envelope evaluated at the distance of edge :math:`e`.

For each edge :math:`e` arriving at atom :math:`i`, cutoff scatter
normalization uses the effective weight

.. math::

   \widetilde c_e=\frac{c_e}{\sqrt{1+\sum_{b\ne e,\, b\to i}c_b^2}}.

A lone edge keeps its envelope. A disappearing neighbor's contribution to
other edges' denominators also tends to zero. Counting neighbors without an
envelope does not have that property.

Feature normalization
---------------------

Set ``model.config.layer_norm.pre_norm_type`` or ``final_norm_type`` to
``merge_rms_norm`` or ``merge_layer_norm``. A value of ``null`` disables that
normalization. For :math:`B` irrep blocks with :math:`C_b` channels and
representation dimension :math:`d_b`, the shared mean square is

.. math::

   v_i = \frac{1}{B}\sum_{b=1}^B
          \frac{\lVert x_{ib}\rVert^2}{C_b d_b}.

Each block uses the same factor :math:`(v_i+\epsilon)^{-1/2}` before its
learned affine transformation. RMS normalization uses the uncentered
features. Layer normalization first subtracts the channel mean within
each invariant scalar block.

In the CGTP interaction, ``BB`` applies pre-normalization before the
interaction, ``AB`` before the product and ``BAB`` before both. Set
``use_first_pre_norm: true`` to include the first layer. Final normalization
acts on the last product output.

``layer_norm.eps: null`` keeps each enabled module's default. A positive
value overrides it without changing the radial MLP normalization.

Residual connections
--------------------

``resnet.merge_type`` selects how each update joins its projected shortcut:
``null`` and ``add`` use ordinary addition; ``scaled_add`` multiplies the update
by :math:`1/\sqrt{N}`, where :math:`N` counts active residual additions across
the representation. A BAB layer contributes two additions, and BB or AB one;
layers without residual connections do not contribute.

``layerscale`` learns one coefficient per irrep/channel, shared across its
components and initialized to 0.1. ``rezero`` learns one scalar per addition,
initialized to zero. These coefficients use Adam without weight decay when
HybridMuon is selected. All four methods keep the shortcut coefficient at one
and work independently of feature normalization.
