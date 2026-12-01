Train your first model
======================

Train a small potential for BaTiO₃, evaluate it on the same validation split
used during training, and load the resulting weights in ASE. The dataset
ships with the `TACE checkout <https://github.com/xvzemin/tace>`__;
no download or GPU is needed.

Run one epoch
-------------

From the repository root, open the directory containing the
`example YAML <https://github.com/xvzemin/tace/blob/main/example/train/TACE/tace.yaml>`__.
It reads the energies, forces and stresses from the 59 structures in
``../../data/BaTiO3.xyz`` and reserves 10% for validation. The overrides below
use eight channels and one CPU process to keep this first run small:

.. code-block:: bash

   cd example/train/TACE
   tace-train -cn tace.yaml misc.device=cpu trainer.accelerator=cpu trainer.devices=1 \
     trainer.max_epochs=1 model.config.num_channel=8 \
     dataset.train_dataloader.num_workers=0 dataset.valid_dataloader.num_workers=0

Stay in this directory for the following steps. Check the validation metrics
in the log and that ``checkpoints_epoch/last.ckpt`` exists. This one-epoch
model demonstrates the workflow, not converged accuracy.

Evaluate the validation frames
------------------------------

Export the trained weights to an eager model:

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt --backend state_dict --device cpu -o bto.pt

The split is recorded in ``valid.index``. In Python, use those frame indices
to write a validation file with its original reference labels:

.. code-block:: python

   from pathlib import Path
   from ase.io import read, write

   ids = [int(i) for i in Path("valid.index").read_text().split()]
   frames = read("../../data/BaTiO3.xyz", index=":")
   write("validation.extxyz", [frames[i] for i in ids])

Evaluate those frames against their references:

.. code-block:: bash

   tace-eval -m bto.pt -i validation.extxyz -b 1 --device cpu -t 1 -o predictions.extxyz

This prints evaluation metrics and writes predictions alongside the reference
labels (e.g. ``TACE_energy`` and ``TACE_forces``). For a final test of
accuracy, use an independent test set, not these validation frames.

Use the trained model in ASE
----------------------------

.. code-block:: python

   from ase.io import read
   from tace.interface.ase import TACEAseCalc

   atoms = read("validation.extxyz", index=0)
   atoms.calc = TACEAseCalc("bto.pt", device="cpu", dtype="float32")
   print(atoms.get_potential_energy(), atoms.get_forces().shape)  # eV, (135, 3)

To train on your own structures, change :doc:`the dataset paths and keys
</guide/data>`. To continue a longer run, keep the training checkpoint and
see :doc:`/guide/training`.
