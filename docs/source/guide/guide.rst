.. _user-guide:

Tutorials
=========

Use a :doc:`released model <foundation>` to :doc:`calculate the energy and
forces of silicon <ase>`, or :ref:`train a potential on BaTiO₃ <first-fit>`
with the data included in the repository.

TACE builds models in `PyTorch <https://pytorch.org/>`__,
trains them with `Lightning <https://lightning.ai/docs/pytorch/stable/>`__
and reads YAML configurations through `Hydra <https://hydra.cc/>`__.
Run the training examples from the directory containing the YAML file.

.. toctree::
   :maxdepth: 1
   :caption: Using pretrained models

   foundation

.. toctree::
   :maxdepth: 1
   :caption: Training models

   training
   Fine-tuning <finetune>
   Checkpoints and export <checkpoint>
   Basis conversion <conversion>

.. toctree::
   :maxdepth: 1
   :caption: Acceleration and deployment

   acceleration
   ase
   lammps
   torchSim
   openmm
   nvalchemi

.. toctree::
   :maxdepth: 1
   :caption: Specialized models

   mTACE <mTACE>
   TACE-LES <les>
   HIP-TACE <hip_tace>

.. toctree::
   :maxdepth: 1
   :caption: Reference

   /reference/properties
   neighbor_list
   scripts
   environment_variables

.. toctree::
   :hidden:
   :maxdepth: 1

   /reference/citation
   /reference/publications
   /development/index
