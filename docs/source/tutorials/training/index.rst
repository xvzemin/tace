Training
========

.. _dataset-downloads:

Dataset downloads
-----------------

* `HEA25 <https://archive.materialscloud.org/records/jkaf5-anv04>`__
* `3BPA <https://acs.figshare.com/articles/dataset/Linear_Atomic_Cluster_Expansion_Force_Fields_for_Organic_Molecules_Beyond_RMSE/16930904>`__
* `CrN <https://gitlab.com/ivannovikov/datasets_for_magnetic_MTP>`__
* `FeAl <https://gitlab.com/ivannovikov/datasets_for_magnetic_MTP>`__
* `Fe-DeepSpin <https://www.aissquare.com/datasets/detail?id=386&name=Fe-DeepSpin&pageType=datasets>`__
* `HORM <https://www.kaggle.com/datasets/yunhonghan/hessian-dataset-for-optimizing-reactive-mliphorm>`__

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

What to edit in ``tace.yaml``
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Section
     - Purpose
   * - :doc:`dataset <../configuration/dataset>`
     - Select files, labels, validation splits and global batch sizes.
   * - :doc:`model.config <../configuration/model>`
     - Set the cutoff, channels, layers, Interaction and Product.
   * - :doc:`loss and synth_metric <../configuration/optimization>`
     - Weight training targets and combine validation errors into a score.
   * - :doc:`optimizer and scheduler <../configuration/optimization>`
     - Choose how to update weights and adjust the learning rate.
   * - :doc:`trainer, dtype and misc <../configuration/trainer>`
     - Choose devices, epochs, precision and random seeds.
   * - ``callbacks`` and ``logger``
     - Save checkpoints, stop early and record metrics.

.. _dataset-format:
.. _training-data:

Use your own structures
~~~~~~~~~~~~~~~~~~~~~~~

Set ``dataset.sources.default.train`` to your extended XYZ file or ASE database.
If you have a separate validation file, replace ``valid_ratio`` with ``valid``.
Use ``dataset.keys`` to map custom labels to :doc:`TACE properties <../reference/properties>`.

For example, if the energy field is named ``REF_energy``, edit the existing
``dataset`` section:

.. code-block:: yaml

   dataset:
     keys: {energy: REF_energy}
     sources:
       default:
         train: train.extxyz
         valid: valid.extxyz

.. _training-graph-cache:

Reuse graphs
~~~~~~~~~~~~

The example keeps graphs in memory. For larger datasets, set
``storage_mode: lmdb`` and point ``shard_dirs`` to a local SSD under ``dataset``.
TACE builds the graph cache on the first run and reuses it on later runs.

.. _resume-training:

Check results and resume
------------------------

The log reports training and validation errors after each epoch.
``full_config.yaml`` records the settings, ``statistics.yaml`` stores the
data statistics and ``checkpoints_epoch/last.ckpt`` contains the latest
training state.

To continue an interrupted run, edit these fields in the original ``tace.yaml``
and run ``tace-train -cn tace.yaml`` again:

.. code-block:: yaml

   resume_from_model: checkpoints_epoch/last.ckpt
   finetune_from_model: null
   finetune: null

To start a new run from existing weights, see :doc:`fine_tuning`.

.. _first-evaluation:

Evaluate a checkpoint
---------------------

If you have a separate labeled test set, run:

.. code-block:: bash

   tace-eval -m checkpoints_epoch/last.ckpt -i test.extxyz -t 1

.. _first-calculator:

Use the trained model
~~~~~~~~~~~~~~~~~~~~~

After :doc:`exporting model.pt <checkpoints>`, load it in the
:doc:`ASE calculator <../deployment/ase>`:

.. code-block:: python

   from pathlib import Path
   from ase.io import read
   from tace.interface.ase import TACEAseCalc

   atoms = read(Path("~/dataset/HEA25/HEA25.extxyz").expanduser(), index=0)
   atoms.calc = TACEAseCalc("model.pt", device="cpu")
   print(atoms.get_potential_energy())

Configuration reference
-----------------------

.. toctree::
   :maxdepth: 1

   ../configuration/index
   ../configuration/dataset
   ../configuration/model
   ../configuration/optimization
   ../configuration/trainer
