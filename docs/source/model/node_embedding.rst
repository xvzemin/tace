Node embedding
==============

``model.config.node_embedding.type: linear`` uses a learned element lookup
table. For geometry-dependent input features, select a tensor variant below.

.. list-table:: Tensor embeddings
   :header-rows: 1

   * - ``node_embedding.type``
     - Angular construction
     - Radial MLP input
   * - ``spherical_tensor``
     - Spherical harmonics
     - Radial basis
   * - ``spherical_tensor_element2``
     - Spherical harmonics
     - Radial basis and both element embeddings
   * - ``wigner_tensor``
     - Inverse Wigner rotation of local scalars
     - Radial basis
   * - ``wigner_tensor_element2``
     - Inverse Wigner rotation of local scalars
     - Radial basis and both element embeddings

Set the radial MLP widths and normalization as in :ref:`radial-mlp`.

.. autoclass:: tace.models.spherical.node.LinearNodeEmbedding
   :no-members:

.. autoclass:: tace.models.spherical.node.SphericalTensorNodeEmbedding
   :no-members:
   :show-inheritance:

.. autoclass:: tace.models.spherical.node.Element2SphericalTensorNodeEmbedding
   :no-members:
   :show-inheritance:

.. autoclass:: tace.models.spherical.node.WignerTensorNodeEmbedding
   :no-members:
   :show-inheritance:

.. autoclass:: tace.models.spherical.node.Element2WignerTensorNodeEmbedding
   :no-members:
   :show-inheritance:
