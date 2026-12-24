EquivariantX
============

EquivariantX (EQX) provides equivariant linear maps, tensor products and
convolutions in four representation spaces. It is included with TACE.
For example, map four scalars and two vectors to three scalars and one
vector on CPU:

.. code-block:: python

   import torch
   import equivariantx as eqx

   linear = eqx.o3.Linear("4x0e + 2x1o", "3x0e + 1x1o", backend="torch")
   x = torch.randn(8, 10)
   print(linear(x).shape)  # torch.Size([8, 6])

Each vector has three components, so the input width is :math:`4+2\times3`.
The first dimension counts independent samples. For whole-model basis
changes, see :doc:`/guide/conversion`.

.. _equivariantx-api:

Operator API
------------

.. toctree::
   :maxdepth: 1

   equivariantx/installation
   Spherical O(3) <equivariantx/api/o3>
   Spherical O(2) <equivariantx/api/o2>
   Cartesian O(3) <equivariantx/api/co3>
   Cartesian O(2) <equivariantx/api/co2>
   Neural networks <equivariantx/api/nn>
   Convolution weights <equivariantx/api/convolutions>
   Utilities <equivariantx/api/tools>
