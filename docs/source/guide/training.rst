Training
========

Train a potential on the 59 BaTiO₃ structures included in the
`TACE repository <https://github.com/xvzemin/tace>`__. This example runs
on CPU and needs no dataset download. To use your own labels, go to
:ref:`dataset-format`. For 3BPA and other benchmarks, see :ref:`dataset-downloads`.

.. _first-fit:

Run one epoch
-------------

Start in a clean checkout to avoid reusing statistics or a previous split.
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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from ase.io import read
   from tace.interface.ase import TACEAseCalc

   atoms = read("validation.extxyz", index=0)
   atoms.calc = TACEAseCalc("bto.pt", device="cpu", dtype="float32")
   print(atoms.get_potential_energy(), atoms.get_forces().shape)  # eV, (135, 3)

.. _dataset-format:

Dataset format
--------------

One training example is an **atomic structure**, not a single atom or bond.
The inputs are the elements and positions, plus the cell and boundary
conditions for periodic systems. In a standard potential, the model learns a
total energy for the structure. A reference force supplies extra information:
it tells the model how that energy changes when one atom moves,
:math:`\mathbf F_i=-\partial E/\partial\mathbf r_i`. For periodic data,
stress likewise constrains the energy response to strain. Train against the
labels your dataset actually contains.

Inspect a labeled structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Return to the repository root to read one frame with `ASE <https://docs.ase-lib.org/>`__:

.. code-block:: python

   from ase.io import read

   atoms = read("examples/data/BaTiO3.xyz", index=0)
   print(len(atoms), atoms.get_potential_energy())          # atoms, total eV
   print(atoms.get_forces().shape, atoms.get_stress().shape)

The frame contains 135 atoms: forces have shape ``(135, 3)`` in eV/Å and
ASE returns six stress components in eV/Å³. The energy is for the **whole
cell**, not per atom. If your file uses different label names, map them in
the training config as shown below.

.. only:: html

   .. dropdown:: Explore the 59 BaTiO₃ structures

      Select a point or use the frame control. Arrows show projected reference
      forces at the same scale across frames. :download:`Download the XYZ <../../../examples/data/BaTiO3.xyz>`.

      .. raw:: html

         <div id="batio3-explorer">
           <p role="status" aria-live="polite">The interactive preview requires JavaScript.</p>
           <div class="explorer-controls" hidden>
             <label>Frame <input type="range" min="0" step="1" value="0"></label>
             <label>View <select><option>Oblique</option><option>xy</option><option>xz</option><option>yz</option></select></label>
             <div class="tace-explorer-plots">
               <svg viewBox="0 0 340 210" role="img" aria-label="Energy per atom versus maximum atomic force; select a point or use the frame control"></svg>
               <svg viewBox="0 0 260 210" role="img" aria-label="Projected atoms and reference force arrows for the selected structure"></svg>
             </div>
           </div>
         </div>

.. _training-data:

Map your own labels
~~~~~~~~~~~~~~~~~~~

For your own data, use an extended XYZ file or an ASE
database. Set the paths and label names in the training YAML. For example,
if your file stores the energy in ``REF_energy`` and forces in ``REF_forces``:

.. code-block:: yaml

   dataset:
     train_file: train.extxyz
     valid_file: valid.extxyz
     keys:
       energy_key: REF_energy
       forces_key: REF_forces

Select the targets in ``loss.loss_property`` and supply a matching loss for each. If you do
not have a validation file, set ``dataset.valid_file: null`` and choose
``dataset.valid_ratio``. See :doc:`/reference/properties` for units and
:doc:`details/dataset` for supported sources and filters.

.. _training-graph-cache:

Cache graphs for repeated training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For data too large to hold in RAM, add a persistent directory to the same
dataset configuration:

.. code-block:: yaml

   dataset:
     storage_mode: lmdb
     shard_dirs: [graphCache]

.. list-table::
   :stub-columns: 1
   :widths: 22 78

   * - First run
     - Structures → build neighbor lists → write LMDB shards → DataLoader
   * - Cache hit
     - Existing LMDB shards → DataLoader

.. tip::

   Put ``dataset.shard_dirs`` on a local SSD, preferably NVMe. For an
   `OMat24 <https://huggingface.co/datasets/facebook/OMAT24>`__ run with
   100 million structures, shuffled reads from a mechanical disk can leave
   GPUs waiting for the DataLoader. If SSD space is limited, prioritize the
   graph cache over the raw files.

To train on several compatible shard sets, list their directories together.
Do not mix graph cutoffs. See :doc:`details/dataset` for other storage modes.

For backend selection and units, see :doc:`neighbor_list`.

.. _dataset-downloads:

Dataset downloads
-----------------

The bundled `BaTiO₃ data <https://github.com/xvzemin/tace/blob/main/examples/data/BaTiO3.xyz>`__
come from `Allegro-pol <https://github.com/mir-group/allegro-pol>`__.
Download the other datasets **before training**. Run the following scripts
from the repository root:

.. list-table::
   :header-rows: 1

   * - Dataset and task
     - Command
     - Where to find the data
   * - `3BPA <https://doi.org/10.1021/acs.jctc.1c00647.s002>`__ — molecular energies and forces
     - ``python examples/data/download_3BPA.py``
     - ``~/dataset/3BPA/``
   * - `MD22 <https://sgdml.org/#datasets>`__ — seven molecular trajectories
     - ``python examples/data/download_MD22.py``
     - ``~/dataset/MD22/xyz/``
   * - `CrN <https://gitlab.com/ivannovikov/datasets_for_magnetic_MTP>`__ — collinear magnetism
     - ``python examples/data/download_CrN.py``
     - ``~/dataset/CrN/``
   * - `FeAl <https://gitlab.com/ivannovikov/datasets_for_magnetic_MTP>`__ — magnetic forces
     - ``python examples/data/download_FeAl.py``
     - ``~/dataset/FeAl/``
   * - `Fe-DeepSpin <https://www.aissquare.com/datasets/detail?id=386&name=Fe-DeepSpin&pageType=datasets>`__ — noncollinear magnetism
     - ``python examples/data/download_FeDeepSpin.py``
     - ``~/dataset/Fe-DeepSpin/``
   * - `HORM <https://www.kaggle.com/datasets/yunhonghan/hessian-dataset-for-optimizing-reactive-mliphorm>`__ — energies, forces and full Hessians
     - ``python examples/data/download_HORM.py``
     - ``~/dataset/HORM/`` (``train.db``, ``valid.db``, ``test.db``)
   * - `MatPES <https://huggingface.co/datasets/materialyze/matpes>`__ — PBE and r²SCAN materials data
     - ``python examples/data/download_MatPES.py``
     - ``~/dataset/MatPES/``, including ``atomic_energies.yaml``

Run the download script before training. The
`HORM script <https://github.com/xvzemin/tace/blob/main/examples/data/download_HORM.py>`__
lists its additional dependency at the top.

Example: train on 3BPA
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python examples/data/download_3BPA.py
   cd examples/train/benchmark/3BPA
   tace-train -cn o3.yaml

The `3BPA benchmark paper <https://pubs.acs.org/doi/10.1021/acs.jctc.1c00647>`__
uses different temperatures to test extrapolation. The `3BPA config <https://github.com/xvzemin/tace/blob/main/examples/train/benchmark/3BPA/o3.yaml>`__
reads ``~/dataset/3BPA/train_300K.xyz``. Use :doc:`mTACE` for CrN and Fe-DeepSpin, and :doc:`hip_tace` for HORM.

Example: train on MD22
~~~~~~~~~~~~~~~~~~~~~~

Choose one system per run. For example, to train the two-layer CGTP model
on DHA:

.. code-block:: bash

   python examples/data/download_MD22.py
   cd examples/train/benchmark/MD22/DHA
   tace-train -cn o3.yaml

For the same model with :ref:`LLR <llr>` or :doc:`LES <les>`, run one of
these commands in the same directory:

.. code-block:: bash

   tace-train -cn o3_llr.yaml
   tace-train -cn o3_les.yaml

Each of the seven system directories provides all three configurations.
They share the two-layer CGTP backbone in ``MD22/base.yaml`` (48 channels,
``Lmax: 2``, ``lmax: 3``, ``correlation: 3``). LLR uses the same correlation
and ``powers: [1]``. The first run builds the system's neighbor lists in
``outputs/graphCache``. Checkpoints and logs are separate under
``outputs/o3/``, ``outputs/o3_llr/`` and ``outputs/o3_les/``.

The download keeps the original NumPy files in ``~/dataset/MD22/raw/`` and
writes one extended XYZ file per trajectory in the original frame order
(Å, eV, eV/Å). Each run uses the entire selected trajectory without a
validation or test split. The reported ``train/forces_rmse`` is a training
metric, not a held-out benchmark score.

Configuration
-------------

A training run needs a YAML file and labeled structures. In a fresh run
directory, start from the `base YAML <https://github.com/xvzemin/tace/blob/main/examples/train/TACE/tace.yaml>`__.
Set the paths relative to the directory where you launch training.

.. list-table::
   :header-rows: 1

   * - YAML section
     - What to set
   * - :doc:`defaults <details/configuration>`
     - Inherit a base YAML and override only the fields that change.
   * - :doc:`dataset <details/dataset>`
     - Sources, labels, splits, graph cache and batch sizes.
   * - :doc:`model <details/model>`
     - Architecture, cutoff, channels and predicted properties.
   * - :doc:`loss, synth_metric, optimizer, scheduler <details/optimization>`
     - Targets, validation score, learning rate and its schedule.
   * - :doc:`trainer, dtype, misc, logger, callbacks <details/trainer>`
     - Devices, precision, random seeds, logs and checkpoints.

Starting training
-----------------

In the directory containing
your YAML, preview the configuration, then train:

.. code-block:: bash

   tace-train -cn tace.yaml --cfg job
   tace-train -cn tace.yaml

To change just the learning rate, for example, append ``optimizer.lr=0.001``
to the second command. To keep that change, put it in a small YAML that
:doc:`inherits the base <details/configuration>`. Use ``null`` for an unset value,
not the string ``"None"``.

Multi-GPU training
~~~~~~~~~~~~~~~~~~

The base YAML uses ``trainer.devices: auto``. On a CUDA host, restrict the
visible devices to run on a subset. For example, from the YAML directory:

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0,1 tace-train -cn tace.yaml

Check the device count and strategy in the training log. For compilation
and backend selection, see :doc:`acceleration`.

Output files
------------

The `standard TACE example <https://github.com/xvzemin/tace/blob/main/examples/train/TACE/tace.yaml>`__
produces the following files:

.. list-table::
   :header-rows: 1

   * - Output
     - What to use it for
   * - ``_full_config.yaml``
     - Inspect the configuration used for the run.
   * - ``statistics_0.yaml``
     - Check the dataset statistics and elemental reference energies for fidelity 0.
   * - ``train.index`` and ``valid.index``
     - Recover the zero-based frame IDs when validation is split from the training source.
   * - ``checkpoints_epoch/*.ckpt``
     - Select a checkpoint by its validation metrics. ``last.ckpt`` is the latest, not necessarily the best.
   * - ``lightning_logs/`` (default logger)
     - Follow training and validation loss and errors across epochs.
   * - ``outputs/``
     - Find Hydra's run log and configuration snapshot.

.. tip::

   TACE reuses existing ``statistics_<fidelity>.yaml`` files in the run
   directory. Keep them when resuming the same experiment. For a different
   dataset or reference-energy convention, start in a fresh directory.

.. _resume-training:

Resuming training
-----------------

To continue an interrupted run with optimizer and scheduler state, keep its
full training checkpoint and use the original training config and split:

.. code-block:: bash

   tace-train -cn tace.yaml resume_from_model=checkpoints_epoch/last.ckpt

To start a new optimizer from existing weights, see :doc:`finetune`.

Evaluation
----------

To evaluate an independent, labeled test set with an eager model:

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt --backend state_dict --device cpu -o model.pt
   tace-eval -m model.pt -i test.extxyz -t 1 --device cpu -o predicted.extxyz

The second command prints the errors and saves predictions. Use ``-t 0``
for prediction without computing metrics.

For a worked example, see :ref:`first-evaluation`. See :doc:`checkpoint`
for the differences between ``.ckpt``, ``.pt`` and ``.pt2``.

Configuration reference
-----------------------

.. toctree::
   :maxdepth: 1

   details/configuration
   details/dataset
   details/model
   details/optimization
   details/trainer
