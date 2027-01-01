Training
========

.. tip::

   Fine-tuning often yields much lower MAE and RMSE than training from scratch,
   but the model can retain biases from pretraining. **Test both models in
   your application.**

   TACE prioritizes accuracy and extrapolation. Distillation for faster MD
   is planned for a future release.

.. only:: html

   .. container:: tace-route-map

      .. image:: /_static/training.svg
         :class: training dark-light
         :alt: Training. Choose or combine FullFT, FreezeFT, LoRAFT and DoRAFT.
               For short-range training from scratch,
               try 2 layers with correlation=3 or at least 3 layers with
               correlation=2. Long-range training is being refactored.
               Distillation is not yet supported.

.. only:: not html

   **Training**

   * **Finetune.** Choose or combine FullFT, FreezeFT, LoRAFT and DoRAFT.
   * **From Scratch.** For short-range models, try 2 layers with
     ``correlation=3`` or at least 3 layers with ``correlation=2``.
     Long-range training is being refactored.
   * **Distillation.** Not yet supported.

.. _dataset-downloads:

Dataset downloads
-----------------

.. list-table::
   :header-rows: 1

   * - Dataset
     - Description
   * - `HEA25 <https://archive.materialscloud.org/records/jkaf5-anv04>`__
     - High-entropy alloys
   * - `3BPA <https://acs.figshare.com/articles/dataset/Linear_Atomic_Cluster_Expansion_Force_Fields_for_Organic_Molecules_Beyond_RMSE/16930904>`__
     - Molecular conformations at different temperatures
   * - `CrN <https://gitlab.com/ivannovikov/datasets_for_magnetic_MTP>`__
     - Paramagnetic chromium nitride
   * - `FeAl <https://gitlab.com/ivannovikov/datasets_for_magnetic_MTP>`__
     - Iron-aluminum alloys with magnetic forces
   * - `Fe-DeepSpin <https://www.aissquare.com/datasets/detail?id=386&name=Fe-DeepSpin&pageType=datasets>`__
     - Iron with noncollinear spins
   * - `HORM <https://www.kaggle.com/datasets/yunhonghan/hessian-dataset-for-optimizing-reactive-mliphorm>`__
     - Molecular Hessians for reactive potentials

Run the matching `download script <https://github.com/xvzemin/tace/tree/main/examples/data>`__
from the repository root. For the default HEA25 example:

.. code-block:: bash

   python examples/data/download_hae25.py

.. _first-fit:

Start training
--------------

.. tip::

   Start with the closest `training example <https://github.com/xvzemin/tace/tree/main/examples/train>`__
   and edit its YAML file.

From the repository root, start the :download:`default example <../../../../examples/train/TACE/tace.yaml>`:

.. code-block:: bash

   cd examples/train/TACE
   tace-train -cn tace.yaml

With ``trainer.devices: auto``, TACE uses all visible GPUs on CUDA.
The global batch size is shared across devices.

.. _configuration-reference:
.. _what-to-edit-in-tace-yaml:

Configuration
-------------

.. list-table::
   :header-rows: 1
   :widths: 20 35 45

   * - Reference
     - YAML fields
     - Purpose
   * - :doc:`Overview <../configuration/index>`
     - ``defaults``
     - Inherit an example and override selected settings.
   * - :doc:`../configuration/dataset`
     - ``dataset``
     - Select files, labels, splits and global batch sizes.
   * - :doc:`../configuration/model`
     - ``model.config``
     - Set the cutoff, layers, channels, Interaction and Product.
   * - :doc:`../configuration/optimization`
     - ``loss``, ``synth_metric``, ``optimizer``, ``scheduler``
     - Weight targets, score validation results and schedule learning rates.
   * - :doc:`../configuration/trainer`
     - ``trainer``, ``dtype``, ``misc``, ``callbacks``, ``logger``
     - Set devices, epochs, precision, seeds, checkpoints and logging.

.. _check-results-and-resume:
.. _resume-training:

Resume training
---------------

To resume from the latest epoch checkpoint, edit the original ``tace.yaml``
and run ``tace-train -cn tace.yaml`` again:

.. code-block:: yaml

   resume_from_model: checkpoints_epoch/last.ckpt
   finetune_from_model: null
   finetune: null

To start a new run from existing weights, see :doc:`fine_tuning`.

.. _checkpoints-and-export:

Checkpoints and export
----------------------

.. container:: tace-choices

   Files

   ``.ckpt``
      :ref:`Resume a run <resume-training>` with its optimizer and progress.

   ``.pt``
      Share weights and statistics for inference, :doc:`fine_tuning` or :doc:`conversion`.

   ``.pt2``
      Run :ref:`compiled inference <tace-export-tutorial>` on a compatible device.

.. _validation-and-logging:

Validation and checkpointing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each validation reports training errors since the start of the epoch and
evaluates the full validation set. TACE runs the test set only after training.

.. tab-set::

   .. tab-item:: Epoch

      By default, ``tace.yaml`` validates and updates ``checkpoints_epoch/last.ckpt``
      after every epoch. To change either interval, edit these fields:

      .. code-block:: yaml

         trainer:
           check_val_every_n_epoch: 1
         callbacks:
           checkpoint_epoch:
             every_n_epochs: 1

   .. tab-item:: Step

      To also validate every 20,000 training batches, edit these fields in
      ``tace.yaml``. Setting ``check_val_every_n_epoch: null`` counts batches
      across epochs. TACE still validates at the end of each complete epoch.

      .. code-block:: yaml

         trainer:
           check_val_every_n_epoch: null
           val_check_interval: 20000
         callbacks:
           checkpoint_epoch:
             save_on_train_epoch_end: true

      To save a checkpoint every 5,000 optimizer steps, uncomment the
      ``callbacks.checkpoint_step`` block and set ``every_n_train_steps: 5000``.
      With gradient accumulation, one optimizer step can span several batches.

      If both validation schedules coincide, TACE validates twice. When both
      checkpoints are due, TACE saves one in ``checkpoints_epoch/`` and one
      in ``checkpoints_step/``.

.. _first-evaluation:

Evaluate a checkpoint
~~~~~~~~~~~~~~~~~~~~~

If you have a separate labeled test set, run:

.. code-block:: bash

   tace-eval -m checkpoints_epoch/last.ckpt -i test.extxyz -t 1

Export weights
~~~~~~~~~~~~~~

From the training directory, export the latest epoch checkpoint:

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt --backend state_dict -o model.pt

``last.ckpt`` is not necessarily the best checkpoint on validation.
Keep it if you plan to resume. For LAMMPS, use the
:doc:`LAMMPS exporter <../deployment/lammps>` instead.

.. _first-calculator:

Use the trained model
~~~~~~~~~~~~~~~~~~~~~

Load ``model.pt`` in the :doc:`ASE calculator <../deployment/ase>`:

.. code-block:: python

   from pathlib import Path
   from ase.io import read
   from tace.interface.ase import TACEAseCalc

   atoms = read(Path("~/dataset/HEA25/HEA25.extxyz").expanduser(), index=0)
   atoms.calc = TACEAseCalc("model.pt", device="cpu")
   print(atoms.get_potential_energy())

.. toctree::
   :hidden:
   :maxdepth: 1

   ../configuration/index
   ../configuration/dataset
   ../configuration/model
   ../configuration/optimization
   ../configuration/trainer
