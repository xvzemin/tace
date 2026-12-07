Train your first model
======================

.. rst-class:: tace-trail

   BaTiO₃ · 59 labeled structures · CPU · one epoch

Train on the data bundled with the `TACE checkout <https://github.com/xvzemin/tace>`__,
then export the weights and use them in ASE. No separate dataset download
is needed. Run in a fresh copy of the example so you do not reuse another
experiment's split or checkpoint.

.. rst-class:: tace-handoff

#. :ref:`Fit → last.ckpt <first-fit>`
#. :ref:`Evaluate → predictions.extxyz <first-evaluation>`
#. :ref:`Use bto.pt in ASE <first-calculator>`

.. _first-fit:

Run one epoch
-------------

From the repository root, open the directory containing the
`example YAML <https://github.com/xvzemin/tace/blob/main/examples/train/TACE/tace.yaml>`__.
It reads energies, forces and stresses from ``../../data/BaTiO3.xyz``.
With the supplied split, 54 structures are used for training and five
for validation. The overrides below use eight channels and one CPU process
to keep this first run small:

.. code-block:: bash

   cd examples/train/TACE
   tace-train -cn tace.yaml \
     misc.device=cpu trainer.accelerator=cpu trainer.devices=1 \
     trainer.max_epochs=1 model.config.num_channel=8 \
     dataset.train_dataloader.num_workers=0 \
     dataset.valid_dataloader.num_workers=0

Stay in this directory. Look for ``val/energy_per_atom_mae`` in the log and
check that ``checkpoints_epoch/last.ckpt`` exists. One epoch tests the
workflow, not converged accuracy.

.. _first-evaluation:

Evaluate the validation frames
------------------------------

Export the trained weights to an eager model:

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt \
     --backend state_dict --device cpu -o bto.pt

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

   tace-eval -m bto.pt -i validation.extxyz -o predictions.extxyz \
     --device cpu -b 1 -t 1

This prints evaluation metrics and writes predictions alongside the reference
labels (e.g. ``TACE_energy`` and ``TACE_forces``). For a final test of
accuracy, use an independent test set, not these validation frames.

.. _first-calculator:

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
