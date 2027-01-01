.. _config-loss:

Loss functions
==============

.. tab-set::

   .. tab-item:: Weighted sum

      .. code-block:: yaml

         loss:
           _target_: tace.training.loss.WeightedSumLoss
           terms:
             - {type: mse_per_atom_energy, weight: 1.0}
             - {type: mse_forces, weight: 5.0}
             - {type: mse_stress, weight: 0.5}

   .. tab-item:: Uncertainty weighting

      .. code-block:: yaml

         # This toy loss adjusts the relative weights of energy, forces
         # and stress during training. The values below are starting weights.
         # In our experience, fixed weights usually work better.
         loss:
           _target_: tace.training.loss.UncertaintyLoss
           terms:
             - {type: mse_per_atom_energy, weight: 1.0}
             - {type: mse_forces, weight: 5.0}
             - {type: mse_stress, weight: 0.5}

Choose a loss
-------------

The prefix determines how to measure the prediction error
:math:`\Delta y = y_{\mathrm{pred}} - y_{\mathrm{ref}}`.

.. list-table::
   :header-rows: 1

   * - Prefix
     - What is averaged
   * - ``mse``
     - Squared component error :math:`(\Delta y)^2`.
   * - ``mae``
     - Absolute component error :math:`|\Delta y|`.
   * - ``l2mae``
     - Frobenius norm :math:`\lVert\Delta y\rVert_{\mathrm{F}} = \sqrt{\sum_i (\Delta y_i)^2}`,
       where :math:`i` runs over all components of a single prediction.
   * - ``huber``
     - :math:`(\Delta y)^2/2` for :math:`|\Delta y|\leq\delta`,
       otherwise :math:`\delta(|\Delta y|-\delta/2)`.
       Set ``delta`` to change the threshold (default 0.01).

The last part of the name is the :doc:`property <../reference/properties>`.

.. dropdown:: Per-atom weights by element

   Use chemical symbols (case-sensitive, e.g. ``He``) or atomic numbers as
   keys. Unlisted elements have weight ``1.0``.

   .. code-block:: yaml

      - {type: mse_forces, element_weights: {H: 0.4}}

.. _loss-names-by-property:

Losses by property
------------------

.. dropdown:: Energy

   .. list-table::
      :header-rows: 1
      :widths: 53 47

      * - Loss type
        - Total energy
      * - ``mse_energy``
        - :math:`\operatorname{mean}_{g}\!\left[(\Delta E_g)^2\right]`
      * - ``mae_energy``
        - :math:`\operatorname{mean}_{g}\!\left[|\Delta E_g|\right]`
      * - ``l2mae_energy``
        - :math:`\operatorname{mean}_{g}\!\left[|\Delta E_g|\right]`
      * - ``huber_energy``
        - :math:`\operatorname{mean}_{g}\!\left[\operatorname{Huber}_{\delta}(\Delta E_g)\right]`

   .. list-table::
      :header-rows: 1
      :widths: 53 47

      * - Loss type
        - Energy per atom
      * - ``mse_per_atom_energy``
        - :math:`\operatorname{mean}_{g}\!\left[(\Delta E_g/N_g)^2\right]`
      * - ``mae_per_atom_energy``
        - :math:`\operatorname{mean}_{g}\!\left[|\Delta E_g/N_g|\right]`
      * - ``l2mae_per_atom_energy``
        - :math:`\operatorname{mean}_{g}\!\left[|\Delta E_g/N_g|\right]`
      * - ``huber_per_atom_energy``
        - :math:`\operatorname{mean}_{g}\!\left[\operatorname{Huber}_{\delta}(\Delta E_g/N_g)\right]`

   Per-atom losses divide the energy error of structure :math:`g` by its atom count
   :math:`N_g` **before** applying the penalty.

.. _force-losses:

.. dropdown:: Forces

   .. tab-set::

      .. tab-item:: Conservative

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - All atoms
            * - ``mse_forces``
              - :math:`\operatorname{mean}_{i,a}\!\left[(\Delta F_{ia})^2\right]`
            * - ``mae_forces``
              - :math:`\operatorname{mean}_{i,a}\!\left[|\Delta F_{ia}|\right]`
            * - ``l2mae_forces``
              - :math:`\operatorname{mean}_{i}\!\left[\lVert \Delta\mathbf F_i\rVert_{\mathrm{F}}\right]`
            * - ``huber_forces``
              - :math:`\operatorname{mean}_{i,a}\!\left[\operatorname{Huber}_{\delta}(\Delta F_{ia})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Free atoms
            * - ``mse_free_forces``
              - :math:`\operatorname{mean}_{i\in\mathcal F,a}\!\left[(\Delta F_{ia})^2\right]`
            * - ``mae_free_forces``
              - :math:`\operatorname{mean}_{i\in\mathcal F,a}\!\left[|\Delta F_{ia}|\right]`
            * - ``l2mae_free_forces``
              - :math:`\operatorname{mean}_{i\in\mathcal F}\!\left[\lVert \Delta\mathbf F_i\rVert_{\mathrm{F}}\right]`
            * - ``huber_free_forces``
              - :math:`\operatorname{mean}_{i\in\mathcal F,a}\!\left[\operatorname{Huber}_{\delta}(\Delta F_{ia})\right]`

         :math:`\mathcal F` contains only labeled atoms with ``fixed: false``. If no atom is free,
         the loss is zero. Energy and stress supervision are unchanged.
         An atom is fixed if explicitly flagged or if ASE constraints or
         ``move_mask`` block all three axes.

      .. tab-item:: Direct

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - All atoms
            * - ``mse_direct_forces``
              - :math:`\operatorname{mean}_{i,a}\!\left[(\Delta F_{ia})^2\right]`
            * - ``mae_direct_forces``
              - :math:`\operatorname{mean}_{i,a}\!\left[|\Delta F_{ia}|\right]`
            * - ``l2mae_direct_forces``
              - :math:`\operatorname{mean}_{i}\!\left[\lVert \Delta\mathbf F_i\rVert_{\mathrm{F}}\right]`
            * - ``huber_direct_forces``
              - :math:`\operatorname{mean}_{i,a}\!\left[\operatorname{Huber}_{\delta}(\Delta F_{ia})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Curl penalty
            * - ``mse_curl_direct_forces``
              - :math:`(\partial_b F_a-\partial_a F_b)^2`

         The curl penalty samples two Cartesian coordinates :math:`a,b` and compares the
         corresponding entries of the predicted force Jacobian. Use it alongside a
         force loss. Positions must require gradients before the forward pass.

.. dropdown:: Stress

   .. tab-set::

      .. tab-item:: Conservative

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Full tensor
            * - ``mse_stress``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta\sigma_{gab})^2\right]`
            * - ``mae_stress``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta\sigma_{gab}|\right]`
            * - ``l2mae_stress``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\sigma}_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_stress``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta\sigma_{gab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Voigt notation
            * - ``mse_voigt_stress``
              - :math:`\operatorname{mean}_{g,a}\!\left[(\Delta s_{ga})^2\right]`
            * - ``mae_voigt_stress``
              - :math:`\operatorname{mean}_{g,a}\!\left[|\Delta s_{ga}|\right]`
            * - ``l2mae_voigt_stress``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\mathbf s_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_voigt_stress``
              - :math:`\operatorname{mean}_{g,a}\!\left[\operatorname{Huber}_{\delta}(\Delta s_{ga})\right]`

         The Voigt vector :math:`\mathbf s` contains :math:`(xx, yy, zz, yz, xz, xy)`. Each shear
         component appears once instead of twice.

      .. tab-item:: Direct

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Full tensor
            * - ``mse_direct_stress``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta\sigma_{gab})^2\right]`
            * - ``mae_direct_stress``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta\sigma_{gab}|\right]`
            * - ``l2mae_direct_stress``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\sigma}_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_direct_stress``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta\sigma_{gab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Voigt notation
            * - ``mse_voigt_direct_stress``
              - :math:`\operatorname{mean}_{g,a}\!\left[(\Delta s_{ga})^2\right]`
            * - ``mae_voigt_direct_stress``
              - :math:`\operatorname{mean}_{g,a}\!\left[|\Delta s_{ga}|\right]`
            * - ``l2mae_voigt_direct_stress``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\mathbf s_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_voigt_direct_stress``
              - :math:`\operatorname{mean}_{g,a}\!\left[\operatorname{Huber}_{\delta}(\Delta s_{ga})\right]`

         The Voigt vector :math:`\mathbf s` contains :math:`(xx, yy, zz, yz, xz, xy)`. Each shear
         component appears once instead of twice.

.. dropdown:: Virials

   .. tab-set::

      .. tab-item:: Conservative

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Total virials
            * - ``mse_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta W_{gab})^2\right]`
            * - ``mae_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta W_{gab}|\right]`
            * - ``l2mae_virials``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\mathbf W_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta W_{gab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Virials per atom
            * - ``mse_per_atom_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta W_{gab}/N_g)^2\right]`
            * - ``mae_per_atom_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta W_{gab}/N_g|\right]`
            * - ``l2mae_per_atom_virials``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\mathbf W_g/N_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_per_atom_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta W_{gab}/N_g)\right]`

      .. tab-item:: Direct

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Virials per atom
            * - ``mse_per_atom_direct_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta W_{gab}/N_g)^2\right]`
            * - ``mae_per_atom_direct_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta W_{gab}/N_g|\right]`
            * - ``l2mae_per_atom_direct_virials``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\mathbf W_g/N_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_per_atom_direct_virials``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta W_{gab}/N_g)\right]`

         Only the per-atom form is available for ``direct_virials``.

.. _hessian-losses:
.. _conservative-hessians:

.. dropdown:: Hessian

   Each :math:`\mathbf H_{ij}` is a :math:`3\times3` block for an ordered atom pair.
   The formulas below are for one structure with :math:`N` atoms. By default,
   ``reduction: structure`` averages the results over labeled structures.
   Use ``reduction: component`` to pool entries across structures instead
   (blocks for L2MAE).

   .. tab-set::

      .. tab-item:: Conservative

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - All atom pairs
            * - ``mse_hessian``
              - :math:`\operatorname{mean}_{i,j,a,b}\!\left[(\Delta H_{ij,ab})^2\right]`
            * - ``mae_hessian``
              - :math:`\operatorname{mean}_{i,j,a,b}\!\left[|\Delta H_{ij,ab}|\right]`
            * - ``l2mae_hessian``
              - :math:`\operatorname{mean}_{i,j}\!\left[\lVert \Delta\mathbf H_{ij}\rVert_{\mathrm{F}}\right]`
            * - ``huber_hessian``
              - :math:`\operatorname{mean}_{i,j,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta H_{ij,ab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Diagonal blocks
            * - ``mse_diagonal_hessian``
              - :math:`\operatorname{mean}_{i,a,b}\!\left[(\Delta H_{ii,ab})^2\right]`
            * - ``mae_diagonal_hessian``
              - :math:`\operatorname{mean}_{i,a,b}\!\left[|\Delta H_{ii,ab}|\right]`
            * - ``l2mae_diagonal_hessian``
              - :math:`\operatorname{mean}_{i}\!\left[\lVert \Delta\mathbf H_{ii}\rVert_{\mathrm{F}}\right]`
            * - ``huber_diagonal_hessian``
              - :math:`\operatorname{mean}_{i,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta H_{ii,ab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Off-diagonal blocks
            * - ``mse_off_diagonal_hessian``
              - :math:`\operatorname{mean}_{i\ne j,a,b}\!\left[(\Delta H_{ij,ab})^2\right]`
            * - ``mae_off_diagonal_hessian``
              - :math:`\operatorname{mean}_{i\ne j,a,b}\!\left[|\Delta H_{ij,ab}|\right]`
            * - ``l2mae_off_diagonal_hessian``
              - :math:`\operatorname{mean}_{i\ne j}\!\left[\lVert \Delta\mathbf H_{ij}\rVert_{\mathrm{F}}\right]`
            * - ``huber_off_diagonal_hessian``
              - :math:`\operatorname{mean}_{i\ne j,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta H_{ij,ab})\right]`

         For :math:`K` random sign vectors, let :math:`\mathbf u_k=\Delta\mathbf H\,\mathbf v_k`.
         Each :math:`\mathbf u_{ik}` is the three-component response error of atom :math:`i`.

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Hessian–vector products (HVPs)
            * - ``mse_hvp_hessian``
              - :math:`\frac{1}{9N^2K}\sum_{k=1}^{K}\lVert\mathbf u_k\rVert_2^2`
            * - ``mae_hvp_hessian``
              - :math:`\operatorname{mean}_{i,k,a}\!\left[|u_{ika}|\right]`
            * - ``l2mae_hvp_hessian``
              - :math:`\operatorname{mean}_{i,k}\!\left[\lVert \mathbf u_{ik}\rVert_{\mathrm{F}}\right]`
            * - ``huber_hvp_hessian``
              - :math:`\operatorname{mean}_{i,k,a}\!\left[\operatorname{Huber}_{\delta}(u_{ika})\right]`

         .. code-block:: yaml

            - {type: mse_hvp_hessian, num_vectors: 1, displacement: null}

         Set ``num_vectors`` to :math:`K` (default 1). With ``displacement: null``, TACE uses
         automatic differentiation, and the projected MSE estimates the full Hessian MSE.
         A positive displacement :math:`d` in Å uses centered force differences instead:

         .. math::

            \mathbf H_{\mathrm{pred}}\mathbf v_k \approx
            \frac{\mathbf F(\mathbf R-d\mathbf v_k)-\mathbf F(\mathbf R+d\mathbf v_k)}{2d}.

         Finite differences require ``model.config.dropout.stochastic_depth: 0``.
         Use the same ``num_vectors`` and ``displacement`` for all HVP terms. Do not mix
         HVP and full Hessian losses. Validation and testing use the full Hessian.

      .. tab-item:: Direct

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - All atom pairs
            * - ``mse_direct_hessian``
              - :math:`\operatorname{mean}_{i,j,a,b}\!\left[(\Delta H_{ij,ab})^2\right]`
            * - ``mae_direct_hessian``
              - :math:`\operatorname{mean}_{i,j,a,b}\!\left[|\Delta H_{ij,ab}|\right]`
            * - ``l2mae_direct_hessian``
              - :math:`\operatorname{mean}_{i,j}\!\left[\lVert \Delta\mathbf H_{ij}\rVert_{\mathrm{F}}\right]`
            * - ``huber_direct_hessian``
              - :math:`\operatorname{mean}_{i,j,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta H_{ij,ab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Diagonal blocks
            * - ``mse_diagonal_direct_hessian``
              - :math:`\operatorname{mean}_{i,a,b}\!\left[(\Delta H_{ii,ab})^2\right]`
            * - ``mae_diagonal_direct_hessian``
              - :math:`\operatorname{mean}_{i,a,b}\!\left[|\Delta H_{ii,ab}|\right]`
            * - ``l2mae_diagonal_direct_hessian``
              - :math:`\operatorname{mean}_{i}\!\left[\lVert \Delta\mathbf H_{ii}\rVert_{\mathrm{F}}\right]`
            * - ``huber_diagonal_direct_hessian``
              - :math:`\operatorname{mean}_{i,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta H_{ii,ab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Off-diagonal blocks
            * - ``mse_off_diagonal_direct_hessian``
              - :math:`\operatorname{mean}_{i\ne j,a,b}\!\left[(\Delta H_{ij,ab})^2\right]`
            * - ``mae_off_diagonal_direct_hessian``
              - :math:`\operatorname{mean}_{i\ne j,a,b}\!\left[|\Delta H_{ij,ab}|\right]`
            * - ``l2mae_off_diagonal_direct_hessian``
              - :math:`\operatorname{mean}_{i\ne j}\!\left[\lVert \Delta\mathbf H_{ij}\rVert_{\mathrm{F}}\right]`
            * - ``huber_off_diagonal_direct_hessian``
              - :math:`\operatorname{mean}_{i\ne j,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta H_{ij,ab})\right]`

         For :doc:`HIP-TACE <../extensions/hip_tace>`, the model predicts the blocks directly.

.. dropdown:: Atomic charges

   .. list-table::
      :header-rows: 1
      :widths: 53 47

      * - Loss type
        - Charge per atom
      * - ``mse_charges``
        - :math:`\operatorname{mean}_{i}\!\left[(\Delta q_i)^2\right]`
      * - ``mae_charges``
        - :math:`\operatorname{mean}_{i}\!\left[|\Delta q_i|\right]`
      * - ``l2mae_charges``
        - :math:`\operatorname{mean}_{i}\!\left[|\Delta q_i|\right]`
      * - ``huber_charges``
        - :math:`\operatorname{mean}_{i}\!\left[\operatorname{Huber}_{\delta}(\Delta q_i)\right]`

.. dropdown:: Dipole

   .. tab-set::

      .. tab-item:: Conservative

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Dipole
            * - ``mse_conservative_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[(\Delta\mu_{ga})^2\right]`
            * - ``mae_conservative_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[|\Delta\mu_{ga}|\right]`
            * - ``l2mae_conservative_dipole``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\mu}_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_conservative_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[\operatorname{Huber}_{\delta}(\Delta\mu_{ga})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Dipole per atom
            * - ``mse_per_atom_conservative_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[(\Delta\mu_{ga}/N_g)^2\right]`
            * - ``mae_per_atom_conservative_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[|\Delta\mu_{ga}/N_g|\right]`
            * - ``l2mae_per_atom_conservative_dipole``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\mu}_g/N_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_per_atom_conservative_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[\operatorname{Huber}_{\delta}(\Delta\mu_{ga}/N_g)\right]`

      .. tab-item:: Direct

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Dipole
            * - ``mse_direct_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[(\Delta\mu_{ga})^2\right]`
            * - ``mae_direct_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[|\Delta\mu_{ga}|\right]`
            * - ``l2mae_direct_dipole``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\mu}_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_direct_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[\operatorname{Huber}_{\delta}(\Delta\mu_{ga})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Dipole per atom
            * - ``mse_per_atom_direct_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[(\Delta\mu_{ga}/N_g)^2\right]`
            * - ``mae_per_atom_direct_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[|\Delta\mu_{ga}/N_g|\right]`
            * - ``l2mae_per_atom_direct_dipole``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\mu}_g/N_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_per_atom_direct_dipole``
              - :math:`\operatorname{mean}_{g,a}\!\left[\operatorname{Huber}_{\delta}(\Delta\mu_{ga}/N_g)\right]`

.. dropdown:: Polarizability

   .. tab-set::

      .. tab-item:: Conservative

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Polarizability
            * - ``mse_conservative_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta\alpha_{gab})^2\right]`
            * - ``mae_conservative_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta\alpha_{gab}|\right]`
            * - ``l2mae_conservative_polarizability``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\alpha}_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_conservative_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta\alpha_{gab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Polarizability per atom
            * - ``mse_per_atom_conservative_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta\alpha_{gab}/N_g)^2\right]`
            * - ``mae_per_atom_conservative_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta\alpha_{gab}/N_g|\right]`
            * - ``l2mae_per_atom_conservative_polarizability``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\alpha}_g/N_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_per_atom_conservative_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta\alpha_{gab}/N_g)\right]`

      .. tab-item:: Direct

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Polarizability
            * - ``mse_direct_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta\alpha_{gab})^2\right]`
            * - ``mae_direct_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta\alpha_{gab}|\right]`
            * - ``l2mae_direct_polarizability``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\alpha}_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_direct_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta\alpha_{gab})\right]`

         .. list-table::
            :header-rows: 1
            :widths: 53 47

            * - Loss type
              - Polarizability per atom
            * - ``mse_per_atom_direct_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[(\Delta\alpha_{gab}/N_g)^2\right]`
            * - ``mae_per_atom_direct_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[|\Delta\alpha_{gab}/N_g|\right]`
            * - ``l2mae_per_atom_direct_polarizability``
              - :math:`\operatorname{mean}_{g}\!\left[\lVert \Delta\boldsymbol{\alpha}_g/N_g\rVert_{\mathrm{F}}\right]`
            * - ``huber_per_atom_direct_polarizability``
              - :math:`\operatorname{mean}_{g,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta\alpha_{gab}/N_g)\right]`

.. dropdown:: Polarization

   .. list-table::
      :header-rows: 1
      :widths: 53 47

      * - Loss type
        - Wrapped error per atom
      * - ``mse_per_atom_polarization``
        - :math:`\operatorname{mean}_{g,a}\!\left[(d_{ga})^2\right]`
      * - ``mae_per_atom_polarization``
        - :math:`\operatorname{mean}_{g,a}\!\left[|d_{ga}|\right]`
      * - ``l2mae_per_atom_polarization``
        - :math:`\operatorname{mean}_{g}\!\left[\lVert \mathbf d_g\rVert_{\mathrm{F}}\right]`
      * - ``huber_per_atom_polarization``
        - :math:`\operatorname{mean}_{g,a}\!\left[\operatorname{Huber}_{\delta}(d_{ga})\right]`

   TACE wraps each fractional component into :math:`(-1/2,1/2]` before dividing
   by the atom count. With cell vectors in the rows of :math:`\mathbf A_g`:

   .. math::

      \mathbf d_g = \frac{\operatorname{wrap}(\Delta\mathbf P_g\,\mathbf A_g^{-1})\,\mathbf A_g}{N_g}.

.. dropdown:: Born effective charges

   .. list-table::
      :header-rows: 1
      :widths: 53 47

      * - Loss type
        - Atomic charge tensor
      * - ``mse_born_effective_charges``
        - :math:`\operatorname{mean}_{i,a,b}\!\left[(\Delta Z^{*}_{i,ab})^2\right]`
      * - ``mae_born_effective_charges``
        - :math:`\operatorname{mean}_{i,a,b}\!\left[|\Delta Z^{*}_{i,ab}|\right]`
      * - ``l2mae_born_effective_charges``
        - :math:`\operatorname{mean}_{i}\!\left[\lVert \Delta\mathbf Z_i^{*}\rVert_{\mathrm{F}}\right]`
      * - ``huber_born_effective_charges``
        - :math:`\operatorname{mean}_{i,a,b}\!\left[\operatorname{Huber}_{\delta}(\Delta Z^{*}_{i,ab})\right]`

.. dropdown:: Collinear magnetic forces

   .. list-table::
      :header-rows: 1
      :widths: 53 47

      * - Loss type
        - Scalar force per atom
      * - ``mse_collinear_magnetic_forces``
        - :math:`\operatorname{mean}_{i}\!\left[(\Delta f_i)^2\right]`
      * - ``mae_collinear_magnetic_forces``
        - :math:`\operatorname{mean}_{i}\!\left[|\Delta f_i|\right]`
      * - ``l2mae_collinear_magnetic_forces``
        - :math:`\operatorname{mean}_{i}\!\left[|\Delta f_i|\right]`
      * - ``huber_collinear_magnetic_forces``
        - :math:`\operatorname{mean}_{i}\!\left[\operatorname{Huber}_{\delta}(\Delta f_i)\right]`

.. dropdown:: Noncollinear magnetic forces

   .. list-table::
      :header-rows: 1
      :widths: 53 47

      * - Loss type
        - Force vector per atom
      * - ``mse_noncollinear_magnetic_forces``
        - :math:`\operatorname{mean}_{i,a}\!\left[(\Delta f_{ia})^2\right]`
      * - ``mae_noncollinear_magnetic_forces``
        - :math:`\operatorname{mean}_{i,a}\!\left[|\Delta f_{ia}|\right]`
      * - ``l2mae_noncollinear_magnetic_forces``
        - :math:`\operatorname{mean}_{i}\!\left[\lVert \Delta\mathbf f_i\rVert_{\mathrm{F}}\right]`
      * - ``huber_noncollinear_magnetic_forces``
        - :math:`\operatorname{mean}_{i,a}\!\left[\operatorname{Huber}_{\delta}(\Delta f_{ia})\right]`

.. dropdown:: Absolute final collinear magnetic moments

   .. list-table::
      :header-rows: 1
      :widths: 53 47

      * - Loss type
        - Moment magnitude per atom
      * - ``mse_abs_final_collinear_magmoms``
        - :math:`\operatorname{mean}_{i}\!\left[(\Delta m_i^{\mathrm{abs}})^2\right]`
      * - ``mae_abs_final_collinear_magmoms``
        - :math:`\operatorname{mean}_{i}\!\left[|\Delta m_i^{\mathrm{abs}}|\right]`
      * - ``l2mae_abs_final_collinear_magmoms``
        - :math:`\operatorname{mean}_{i}\!\left[|\Delta m_i^{\mathrm{abs}}|\right]`
      * - ``huber_abs_final_collinear_magmoms``
        - :math:`\operatorname{mean}_{i}\!\left[\operatorname{Huber}_{\delta}(\Delta m_i^{\mathrm{abs}})\right]`

   The target is the magnitude of the final moment, :math:`m_i^{\mathrm{abs}}=|m_i|`.
