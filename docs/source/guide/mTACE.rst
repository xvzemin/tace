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
``checkpoints_epoch/last.ckpt``; use :ref:`magnetic-relaxation` to pass magnetic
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

See :ref:`magnetic-symmetries` for the symmetry choices and :ref:`dataset-downloads`
for the original datasets.

.. _magnetic-relaxation:

Magnetic relaxation (experimental)
----------------------------------

TACE provides a development-stage ASE optimizer for self-consistent magnetic
and structural relaxation.  The workflow is fixed rather than a simultaneous
update of all six per-atom components:

#. Hold the atomic structure and cell fixed and relax the non-collinear
   magnetic moments until ``mag_fmax`` is below its threshold.
#. Hold the converged magnetic moments fixed and take one atomic-coordinate
   step.
#. Repeat the magnetic relaxation at the updated structure.
#. Continue until both the magnetic and atomic force criteria are satisfied.

Optional cell relaxation
~~~~~~~~~~~~~~~~~~~~~~~~

Cell relaxation is disabled by default.  When ``optimize_cell=True``, the cell
is updated together with the atomic coordinates during the structural step and
``cell_fmax`` is also checked.  The calculator must provide stress for this
mode.  Models without a stress output can use the default fixed-cell workflow.

Example
~~~~~~~

The magnetic input is mapped to the corresponding ``Atoms`` array through
``GeneralTACEAseCalc.keys``.  See :doc:`ase` for the general additional-input
calculator interface.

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

The complete executable example keeps all settings as uppercase constants in
``examples/ase/magnetic_relax.py``.

.. autoclass:: tace.interface.ase.optimizer.MagneticFIRE
   :no-members:
   :show-inheritance:
