Model recipes
=============

Use the ordinary :doc:`training` workflow. The dataset and target determine
which `example YAML <https://github.com/xvzemin/tace/tree/main/examples/train>`__ to start from.

.. list-table::
   :header-rows: 1

   * - What you want to fit
     - Data to start with
     - Recipe
   * - Energy with long-range electrostatics
     - BaTiO₃ (bundled)
     - :doc:`TACE-LES <les>`
   * - Energy and derivatives with respect to atomic moments
     - CrN (no SOC) or Fe-DeepSpin (SOC)
     - :doc:`mTACE <mTACE>`
   * - A Cartesian Hessian block for each ordered atom pair
     - HORM
     - :doc:`HIP-TACE <hip_tace>`

:doc:`Dataset downloads </start/data>` lists where each script writes its files.

.. toctree::
   :hidden:
   :maxdepth: 1

   les
   mTACE
   hip_tace
