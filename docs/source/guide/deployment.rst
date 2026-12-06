Inference and deployment
========================

Start with a released model name or an exported state-dictionary ``.pt``.
Choose the interface that will own the atoms and neighbor list:

.. grid:: 1 1 2 2
   :gutter: 2
   :class-container: tace-cards

   .. grid-item-card:: Predict or relax in ASE
      :link: ase
      :link-type: doc

      Released model name → ASE calculator. No export needed.

   .. grid-item-card:: Evaluate batches in TorchSim
      :link: torchSim
      :link-type: doc

      Get one energy per system and one force vector per atom in a single call.

   .. grid-item-card:: Run LAMMPS
      :link: lammps
      :link-type: doc

      Model → ML-IAP loader ``.pt`` → LAMMPS. For AOTI, keep the companion ``.pt2``.

   .. grid-item-card:: Run compiled inference
      :link: tace-export-tutorial
      :link-type: ref

      Export eager weights to an AOTI ``.pt2`` and check its forces on the target device.

For :doc:`OpenMM <openmm>` use the ASE potential; for :doc:`NValCHEMI
<nvalchemi>` use the toolkit wrapper. :doc:`Magnetic relaxation <magnetic_relax>`
alternates spin and structure updates. To :ref:`resume training
<resume-training>`, keep the original checkpoint rather than an inference export.

.. dropdown:: Looking for the v0.2.4 USPEX example?

   That workflow called TACE **through LAMMPS ML-IAP**, not through a
   TACE–USPEX calculator. See the `archived v0.2.4 instructions
   <https://github.com/xvzemin/tace/blob/v0.2.4/docs/source/guide/uspex.rst>`__
   for the external setup. Use the :doc:`current LAMMPS recipe <lammps>`
   to export and test the potential.

.. toctree::
   :maxdepth: 1

   ase
   torchSim
   lammps
   openmm
   nvalchemi
   magnetic_relax
