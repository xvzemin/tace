Inference and deployment
========================

Choose by what you want to run:

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Predict or relax in ASE
      :link: ase
      :link-type: doc

      Released model name → ASE calculator. No export needed.

   .. grid-item-card:: Run compiled inference
      :link: checkpoint
      :link-type: doc

      Eager weights → AOTI ``.pt2`` → ASE or TorchSim on a compatible device.

   .. grid-item-card:: Run LAMMPS
      :link: lammps
      :link-type: doc

      Model → ML-IAP loader ``.pt`` → LAMMPS. For AOTI, keep the companion ``.pt2``.

   .. grid-item-card:: Resume training
      :link: resume-training
      :link-type: ref

      Original config + full ``.ckpt`` → restore optimizer and training progress.

.. toctree::
   :maxdepth: 1

   ase
   torchSim
   lammps
   openmm
   nvalchemi
   magnetic_relax
