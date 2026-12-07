mTACE: train magnetic potentials
================================

Choose the recipe by the symmetry of the **reference calculations**.
Without spin–orbit coupling (SOC), all spins can rotate **together** while
the lattice stays fixed. With SOC, that rotation can change the energy.

.. tab-set::

   .. tab-item:: CrN · no SOC

      From the repository root, download the collinear data, then train:

      .. code-block:: bash

         python examples/data/download_CrN.py
         cd examples/train/mTACE
         tace-train -cn nosoc_o2_mtace.yaml

      This construction preserves spin rotations and time reversal with
      standard e3nn. Do not use independent spin rotations to augment SOC data.

   .. tab-item:: Fe-DeepSpin · SOC

      Install :ref:`time-reversal e3nn <install-time-reversal>`. From the
      repository root:

      .. code-block:: bash

         python examples/data/download_FeDeepSpin.py
         cd examples/train/mTACE
         tace-train -cn soc_o2_mtace.yaml

      Use ``soc_w6j_mtace.yaml`` for the Wigner-6j interaction instead.

Keep the `magnetic YAMLs <https://github.com/xvzemin/tace/tree/main/examples/train/mTACE>`__
and their sibling ``TACE`` directory together. The run writes
``checkpoints_epoch/last.ckpt``; use :doc:`magnetic_relax` to pass magnetic
moments to this model in ASE.

Bring your own spin data
------------------------

* Supply ``initial_noncollinear_magmoms`` as one three-component vector per
  atom. For collinear data use :math:`(0,0,m_i)` with the **signed** scalar.
  Magnetic-force labels (the examples use ``noncollinear_magnetic_forces``)
  have the same shape and convention
  :math:`-\partial E/\partial\mathbf m_i`. If unavailable, remove their
  loss and validation metrics together.
* Set ``model.config.fidelity[].magnetic_scale`` per element and fidelity,
  in magnetic-moment units. This is **not** the neighbor cutoff in Å.
  The Fe recipe uses ``{26: 5.0}``. With ``null``, the estimate from training
  statistics is :math:`1.2\max_i\lVert\mathbf m_i\rVert+0.1` for that
  element. Check that your intended moment range lies strictly below it:
  the magnetic radial coordinate saturates at the cutoff.

See :ref:`magnetic-symmetries` for the symmetry choices and :doc:`/start/data`
for the original datasets.
