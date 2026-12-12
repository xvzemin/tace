.. _user-guide:

Tutorials
=========

Choose the task that matches what you already have. New to TACE?
:doc:`Run the silicon prediction </start/predict>` or :doc:`train on the
bundled BaTiO₃ dataset </start/train>` before bringing your own files.

.. grid:: 1 1 2 2
   :gutter: 2
   :class-container: tace-cards

   .. grid-item-card:: :octicon:`database;1em` I have labeled structures
      :link: training
      :link-type: doc

      Prepare an XYZ or database and a training YAML. Fit a potential,
      find its checkpoint and evaluate it on held-out structures.

   .. grid-item-card:: :octicon:`package;1em` I have a trained model
      :link: deployment
      :link-type: doc

      Use the weights directly in ASE, run a batch with TorchSim, or
      export a loader for molecular dynamics in LAMMPS.

Training and model recipes
--------------------------

* **From scratch:** :doc:`prepare data <data>` → :doc:`train and evaluate
  <training>` → :doc:`save the model <checkpoint>`. A training YAML configures
  a `PyTorch <https://pytorch.org/>`__ model and a
  `Lightning <https://lightning.ai/docs/pytorch/stable/>`__ trainer.
  :doc:`Hydra defaults and overrides <details/defaults>` let you change one
  setting without copying the full configuration.
* **Transfer:** :doc:`fine-tune <finetune>` all weights, freeze selected layers
  or fit LoRAFT and DoRAFT adapters. To continue the *same* optimizer instead, :ref:`resume
  the run <resume-training>`.
* **Different physics:** :doc:`LES <les>` adds long-range electrostatics,
  :doc:`mTACE <mTACE>` fits magnetic energies and forces, and
  :doc:`HIP-TACE <hip_tace>` predicts Hessians directly.

Inference and simulation
------------------------

* **Use Python:** :doc:`ASE <ase>` for a single structure, :doc:`TorchSim
  <torchSim>` for batches, :doc:`OpenMM <openmm>` for an OpenMM system, or
  :doc:`NValCHEMI <nvalchemi>` for the ALCHEMI toolkit.
* **Run dynamics:** :doc:`LAMMPS ML-IAP <lammps>` starts with a zero-step
  force check. For coupled spin and structure relaxation, see
  :doc:`magnetic_relax`.
* **Change execution:** :doc:`convert a spherical or Cartesian model
  <conversion>` without retraining, or :doc:`enable acceleration
  <acceleration>` for training and inference.

Looking up a setting? :doc:`Training YAML </reference/configuration>` ·
:doc:`CLI commands <scripts>` · :doc:`Pretrained models <foundation>` ·
:doc:`Environment variables <environment_variables>`.

.. toctree::
   :hidden:
   :maxdepth: 1

   data
   training
   finetune
   conversion
   acceleration
   deployment
   recipes
