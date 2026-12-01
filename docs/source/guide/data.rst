Prepare training data
=====================

Download your structures first; :doc:`/start/data` lists the supplied datasets
and download scripts. For your own data, use an extended XYZ file or an ASE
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
----------------------------------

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

.. toctree::
   :maxdepth: 1

   neighbor_list
