.. _equivariantx-api-nn:

Neural network modules
======================

.. automodule:: equivariantx.nn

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

.. autoclass:: equivariantx.nn.SplineConvWeights
   :members: forward

.. autoclass:: equivariantx.nn.SampleConvWeights
   :members: forward

Graph attention
---------------

.. autoclass:: equivariantx.nn.StreamingGraphAttention
   :members: forward
