Model recipes
=============

Each recipe starts from a YAML in the
`training examples <https://github.com/xvzemin/tace/tree/main/example/train>`__.
Choose :doc:`les` for long-range electrostatics, :doc:`mTACE` for a potential
that depends on magnetic moments, or :doc:`hip_tace` to predict a Hessian
directly. Each uses the ordinary :doc:`training` workflow unless noted.

.. toctree::
   :maxdepth: 1

   les
   mTACE
   hip_tace
