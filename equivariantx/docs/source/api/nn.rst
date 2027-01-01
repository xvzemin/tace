.. _equivariantx-api-nn:

Neural network modules
======================

.. module:: equivariantx.nn

Neural network modules shared across representations.

.. autoclass:: equivariantx.nn.SigmaReparam
   :members: forward, spectral_norm, update

.. autoclass:: equivariantx.nn.IrrepSigmaReparam
   :members: forward, update

.. autoclass:: equivariantx.nn.PolynomialActivation
   :members: forward

.. autoclass:: equivariantx.nn.EquivariantLayerNorm
   :members: forward

.. autoclass:: equivariantx.nn.MergeRmsNorm
   :members: forward

.. autoclass:: equivariantx.nn.MergeLayerNorm
   :members: forward

.. autoclass:: equivariantx.nn.GraphSoftmax
   :members: forward

.. autofunction:: equivariantx.nn.graph_softmax

.. autoclass:: equivariantx.nn.GroupedRadialMLP

.. autoclass:: equivariantx.nn.SphericalBesselBasis
   :members: forward

.. autofunction:: equivariantx.nn.spherical_bessel_jn

.. autofunction:: equivariantx.nn.fourier_radial

.. autofunction:: equivariantx.nn.uniform_cubic_spline

Graph attention
---------------

.. autoclass:: equivariantx.nn.StreamingGraphAttention
   :members: forward
