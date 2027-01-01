mTACE: train magnetic potentials
================================

Choose the recipe by the symmetry of the **reference calculations**.
Without spin–orbit coupling (SOC), all spins can rotate **together** while
the lattice stays fixed. With SOC, that rotation can change the energy.

.. tab-set::

   .. tab-item:: CrN · no SOC

      From the repository root, download the collinear data with
      :download:`examples/data/download_CrN.py <../../../../examples/data/download_CrN.py>`
      and train with :download:`examples/train/mTACE/nosoc_o2_mtace.yaml <../../../../examples/train/mTACE/nosoc_o2_mtace.yaml>`:

      .. code-block:: bash

         python examples/data/download_CrN.py
         cd examples/train/mTACE
         tace-train -cn nosoc_o2_mtace.yaml

      This construction preserves spin rotations and time reversal with
      standard e3nn. Do not use independent spin rotations to augment SOC data.

   .. tab-item:: Fe-DeepSpin · SOC

      Install :ref:`time-reversal e3nn <install-time-reversal>`. From the repository
      root, run :download:`examples/data/download_FeDeepSpin.py <../../../../examples/data/download_FeDeepSpin.py>`
      and train with :download:`examples/train/mTACE/soc_o2_mtace.yaml <../../../../examples/train/mTACE/soc_o2_mtace.yaml>`:

      .. code-block:: bash

         python examples/data/download_FeDeepSpin.py
         cd examples/train/mTACE
         tace-train -cn soc_o2_mtace.yaml

The CrN configuration inherits the SOC configuration, which in turn inherits
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`.
Keep both magnetic YAML files in ``examples/train/mTACE/``. The run writes
``checkpoints_epoch/last.ckpt``; use :ref:`magnetic-relaxation` to pass magnetic
moments to this model in ASE.

Bring your own spin data
------------------------

* Give each atom a vector ``initial_noncollinear_magmoms``. For collinear
  data, use :math:`(0,0,m_i)` with the signed moment. Magnetic forces
  :math:`-\partial E/\partial\mathbf m_i` have the same shape.
* Set ``model.config.fidelity[].magnetic_scale`` above the largest moment
  for each element, e.g. ``{Fe: 5.0}`` for Fe. Use ``null`` to estimate it
  from the training set.
* Choose :ref:`spin transformations <training-augmentation>` that preserve
  the symmetries of your reference data.

See :ref:`magnetic-symmetries` for the symmetry choices and :ref:`dataset-downloads`
for the original datasets.

.. _magnetic-relaxation:

Magnetic relaxation (experimental)
----------------------------------

``MagneticFIRE`` relaxes spins at fixed geometry, takes one structural
step and repeats until both magnetic and atomic forces converge.
To update the cell as well, use ``optimize_cell=True`` with a model that
predicts stress. This adds the ``cell_fmax`` check.

See :download:`examples/ase/magnetic_relax.py <../../../../examples/ase/magnetic_relax.py>` for an ASE example.
Map magnetic inputs with ``GeneralTACEAseCalc.keys`` as in :doc:`../deployment/ase`.

.. dropdown:: Relax a structure with a spin array

   .. code-block:: python

      from ase.io import read

      from tace.interface.ase import GeneralTACEAseCalc, MagneticFIRE

      atoms = read("input.xyz")
      atoms.calc = GeneralTACEAseCalc(
          model="model.pt",
          keys={"initial_noncollinear_magmoms": "spin"},
      )

      optimizer = MagneticFIRE(
          atoms,
          magmom_key="spin",
          optimize_cell=False,
          position_fmax=0.05,
          magmom_fmax=0.01,
          position_maxstep=0.1,
          magmom_maxstep=0.02,
          magmom_steps=1000,
      )
      optimizer.run(steps=1000)

.. dropdown:: Optimizer API

   .. autoclass:: tace.interface.ase.optimizer.MagneticFIRE
      :no-members:
      :show-inheritance:
