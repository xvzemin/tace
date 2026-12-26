Dataset
=======

Configure structure sources, property keys, graph storage and data loaders.

.. _training-named-sources:

Named sources and prediction heads
-----------------------------------

A **source** selects files, property keys, sampling and metrics. A **fidelity**
selects a prediction head and its energy references. Several sources can use
the same head. Replace ``dataset.sources.default`` in ``examples/train/TACE/tace.yaml``
with the named sources below and define the corresponding heads in
``model.config.fidelity``.

.. code-block:: yaml

   dataset:
     train_dataloader: {global_batch: 512, shuffle: true}
     isolated_atoms: {omat24: {repeats: 640}, oc25: 0.01}
     sources:
       omat_aimd:
         fidelity: omat24
         train: [aimd/npt.tar.gz, aimd/nvt.tar.gz]
         valid: aimd/val
         repeats: 4
       omat_rattle:
         fidelity: omat24
         train: rattle/train
         valid: rattle/val
         test: rattle/test.xyz
         repeats: 2
         diatoms: pairs.xyz
         diatoms_repeats: 4
       oc25:
         train: oc25/train
         valid: oc25/val
         valid_limit: 1000
         repeats: 16
         keys: {stress: null}
         loss_weights: {energy: 1.0, forces: 1.0}

For a single head, omit ``fidelity``. With multiple heads, the default is the
source name. Set ``fidelity`` to a name in ``model.config.fidelity`` to share a head.
Each split accepts a file, directory or flat list of paths. Paths within a
source contribute to the same metrics. Use separate source names for separate
test reports.

The default ``auto`` reader recognizes ASE files, SQLite and ASE-LMDB.
Directory searches include subdirectories. Tar, gzip-, bzip2- or xz-compressed
tar, and ZIP archives are read in archive order. Use ``data.tar.gz/train``
and ``data.tar.gz/val`` to select separate directories in one archive.
A source can override ``dataset.shard_dirs`` with its own ``shard_dirs``.
Multi-GPU LMDB construction can stage the next member while building the
current one. Allow space for
both under ``record_cache_dir``, which defaults to ``shard_dirs[0]/records``.
TACE uses ``rapidgzip`` to decompress ``.tar.gz`` and ``.tgz`` inputs with up to
eight CPU threads. It falls back to Python's standard library if ``rapidgzip``
is unavailable.


Sampling and supervision
~~~~~~~~~~~~~~~~~~~~~~~~

* ``repeats`` is the number of passes over a training source, including its
  separate diatom file. The default is one.
  The example repeats AIMD four times, rattled structures twice and OC25
  sixteen times. Validation, test and statistics ignore these multipliers.
* Repetitions use indices, not copies of cached graphs. The sampler shuffles
  all draws together. A single batch need not match the full-epoch proportions.
* ``isolated_atoms`` adds one 20 Å cubic box per element and enabled
  head. Use ``{repeats: 640}`` to sample each element 640 times per epoch
  for that head, independently of source repeats.
  A plain integer specifies repetitions of the element set. A fraction such
  as ``0.01`` targets 1% of the original training structures for that head,
  rounded to the nearest complete set. Smaller targets use a partial set.
  For plain integers and fractions, sources sharing a head split the pool in
  proportion to their original sizes and apply their own repeat counts.
  Omit a head or set its count to zero to disable it. Each head needs explicit
  ``atomic_energy`` values in eV, as a mapping by atomic number or element symbol, or
  ``{file: references.yaml, key: energies}``. A list in the file is indexed
  by atomic number and requires a model or head element list. For tables
  indexed by atomic number and then charge, TACE selects charge zero.
  Forces are zero. The box is periodic with zero stress only if the first
  graph in each training source for that head is fully periodic. Otherwise
  the atom is nonperiodic with no stress label. Keep different boundary
  conditions in separate sources. Repetition uses the sampler, not graph copies.
* ``diatoms`` adds externally labelled two-atom structures to a training source.
  ``diatoms_repeats`` multiplies the number of pairs in that pool before sampling.
  Neither reference pool is filtered or included in validation, test or
  statistics. Dimers in ordinary training files follow the usual filters.

``model.config.atomic_numbers`` sets the shared element table. An optional
``atomic_numbers`` list on a fidelity restricts its sources and isolated-atom
augmentation to those elements. Set ``atomic_numbers: auto`` on a head to
use the union of its unfiltered training and validation elements. Provide a finite, nonzero neutral
``atomic_energy`` for every listed element. Other slots start with zero
reference energy, unit scale and zero shift. A restricted head never fits
missing references from training labels.

``loss_weights`` multiplies training loss weights by property, not sample counts.
Absent labels, fields disabled with ``null`` and stress in nonperiodic systems
have zero weight. Metrics omit unlabelled targets. For example:

* ``val/omat_aimd/forces_mae`` and ``val/omat_rattle/forces_mae`` report each source.
* ``val/fidelity/omat24/forces_mae`` pools both sources of the OMat24 head.
* ``val/forces_mae`` pools all labelled force components across heads.

MAE divides the sum of absolute errors by the number of valid components.
RMSE takes the square root after dividing the sum of squared errors by the
same count. These reductions pool components across batches, sources and
ranks, not the reported source averages. The validation composite renormalizes its
weights over available aggregate metrics. ``statistics.yaml`` stores one entry per head,
pooling the original training splits that share it.


Readers and split selection
---------------------------

Set ``dataset.reader`` to ``auto`` (default), ``ase``, ``ase_db`` or ``aselmdb``.
A source can override the reader and individual entries of ``dataset.keys``.
Use the property names in :doc:`/reference/properties`. For example:

.. code-block:: yaml

   dataset:
     keys: {energy: REF_energy, forces: REF_forces}
     sources:
       bulk:
         train: [bulk.xyz, extra.db]
         valid_ratio: 0.1
       slabs:
         train: slabs.aselmdb
         valid: slabs-valid.aselmdb
         keys: {energy: total_energy, stress: null}
       molecules:
         test: test.xyz
         keys: ${dataset.sources.slabs.keys}

Each graph includes ``total_charge`` and ``total_spin`` regardless of the model.
The reader uses these structure-level fields first, then ``charge`` and
``spin``. Explicit ``keys`` mappings override the defaults. A missing field
has value 0 and weight 0. Spin multiplicity 1 denotes a singlet.
Per-atom charge and spin arrays are not used for these fields.

Each training source can specify one validation method:

* ``valid``: one or more separate paths.
* ``valid_ratio``: hold out a fraction of the training structures using
  ``dataset.split_seed``. The split precedes filtering and augmentation.
* ``valid_index``: a file of distinct zero-based indices, one per line.
  The remaining structures form the training set. Set ``train_index`` to
  specify a disjoint subset in a particular order.

Omit all three for a source without validation. When overriding a recipe,
set its inherited ``valid_ratio`` to ``null`` before specifying a validation file.
If no source provides validation, choose a scheduler that does not monitor
validation metrics. ``train_limit``, ``valid_limit``, ``test_limit`` and
``diatoms_limit`` restrict the corresponding input to its first N structures.
For a split derived from training, ``train_limit`` applies before splitting.

Source files are read-only. ASE-LMDB, SQLite, XYZ and trajectory readers support
indexed access. Other ASE formats are converted once to a compressed record cache
at ``shard_dirs[0]/records``. ``record_cache_dir`` overrides this location;
``null`` disables the record cache.

Graph storage
-------------

``storage_mode`` selects:

* ``memory``: construct graphs once in RAM.
* ``lmdb``: store each graph as an independently compressed Zstandard record.
* ``on_the_fly``: construct neighbors for each requested batch.

.. code-block:: yaml

   dataset:
     reader: aselmdb
     sources:
       omat24:
         train: /data/omat24/train
         valid: /data/omat24/val
     storage_mode: lmdb
     shard_dirs: [graphCache]
     cache_size: 0
     neighborlist_backend: alchemiops
     graph_batch_size: 256
     graph_workers: 0
     train_dataloader:
       _target_: tace.dataset.dataloader.GraphDataLoader
       global_batch: 32
       shuffle: true
       num_workers: 4
       persistent_workers: true
       pin_memory: true

Positions, cells, floating labels and weights are stored in float64. Atomic
numbers, edge indices, periodic image indices and fidelity indices are integers.
The model constructs element features from atomic numbers.

.. dropdown:: Example graph cache layout

   .. code-block:: text

      graphCache/
        omat24/
          <train-id>/train_shard<unique-id>_000000.lmdb/
          <valid-id>/valid_shard<unique-id>_000000.lmdb/

Completed caches load before the original structures are opened. The cache
location depends on the source, paths, reader, field mapping, head index and
split selection. Use a fresh cache if raw files change in place.

To read already built graphs, point each split at the directory containing
its shards. The stored fidelity indices are used as written.

.. code-block:: yaml

   dataset:
     storage_mode: lmdb
     sources:
       bulk:
         reader: graph
         train: [/ssd/train-a, /ssd/train-b]
         valid: /ssd/valid

Combine compatible datasets by placing their completed shard directories together,
retaining their names and contents. Cutoffs and required label
fields must match, and fidelity indices must have the same meaning. Unused labels
are omitted during decoding. Statistics can be reused across shard sets with
the same element table. Move the statistics files to recompute them.

Large graph shards store byte ranges in LMDB and independent Zstandard frames
in ``frames.zst``. Keep all files in each shard together. On Linux, shuffled
batches can prefetch these ranges from rotational disks without changing
the sampler order. Small shards may store the frames directly in LMDB.

To compact an existing split, copy it to a new directory:

.. code-block:: bash

   python -m tace.dataset.io.cache --source /hdd/train --destination /ssd/train

The copy verifies each decompressed graph and its node and edge counts before
publishing the shard. Repeat the same command to resume an interrupted copy.
Point the corresponding ``reader: graph`` split at the destination.

See :ref:`where to place the graph cache <training-graph-cache>`.
``cache_size`` sets decoded samples retained per worker; zero disables this cache
while retaining the operating-system page cache.

Batching fields
---------------

``GraphDataLoader`` concatenates tensor fields along axis 0 and stacks scalars.
For ``edge_index``, it concatenates along axis 1 and adds the number of preceding
nodes. Names containing ``index`` do not trigger an offset.

.. code-block:: python

   from tace.dataset.dataloader import GraphDataLoader
   from tace.dataset.quantity import BatchRule

   rules = {
       "triplet_index": BatchRule(dim=1, offset="edges"),
       "graph_tensor": BatchRule(dim=None),
   }
   loader = GraphDataLoader(dataset, batch_size=32, rules=rules)

A property can specify a default rule in ``PROPERTIES[name]["batch"]``.
Loader rules take precedence. Use ``batch.to_graphs()`` to restore local indices.

Graph construction
------------------

The default ``alchemiops`` backend constructs neighbors for packed batches
in float64 on CUDA or CPU. ``graph_workers`` controls CPU preprocessing
threads independently of data-loader workers.

.. code-block:: yaml

   dataset:
     neighborlist_backend: alchemiops
     graph_device: null
     graph_batch_size: 256

For offline construction, ``graph_device: null`` uses all visible GPUs or CPU
when no GPU is available. An explicit device, such as ``cpu`` or ``cuda:0``,
selects one device; ``[cuda:0, cuda:1]`` selects several. ``all`` requires a GPU.
``graph_batch_size`` is per device;
``graph_workers`` does not select the number of GPUs.

Disk construction preserves sample order across workers. Each source has
one progress bar per split. Indexed inputs show graph counts. For archives
without a sample limit, the percentage estimates progress by compressed
input size; the graph count and throughput use processed structures.

In multi-rank DDP, rank zero builds the shared disk cache on the selected
devices. With ``memory`` storage, each rank builds its own graphs on its
current device by default.

``on_the_fly`` supports one device: ``null`` selects the current GPU or CPU.
CUDA online construction requires ``num_workers: 0`` in every loader.

Statistics
----------

Statistics and fitted atomic reference energies use the complete training split,
before filtering, epoch sampling or augmentation. Validation and test labels do
not enter these statistics. Finetuning and resume reuse model statistics.

.. code-block:: yaml

   dataset:
     statistics_dataloader:
       global_batch: 16384
       num_workers: 0

``misc.device: auto`` selects CUDA for statistics when available and allowed
by ``trainer.accelerator``, otherwise CPU.
Disk LMDB statistics use all visible GPUs when ``misc.device: cuda``. An explicit
device, such as ``cuda:0``, selects one GPU. Externally launched distributed ranks
use their own device. CPU and other storage modes use the configured single
device. Reductions use float64 and display one statistics progress bar.

The statistics batch is shared across active statistics devices. Decoding also consumes host memory. Statistics workers
default to zero independently of training; explicit workers prefetch one batch
by default, with memory use multiplied by the number of devices.

Training filters
----------------

``dataset.filter`` selects complete training graphs without rewriting the cache.
It is disabled by default. When enabled, connectivity, translational and rotational
force consistency, and force–stress consistency are checked. Other numeric bounds default to ``null``
(no limit). An isolated reference atom (one site with no periodic image inside
the cutoff) always passes, regardless of its labels or any enabled limit.
One-site crystals with an active periodic image, and all multi-atom structures,
are subject to the enabled rules. For example:

.. code-block:: yaml

   dataset:
     filter:
       enabled: true
       max_edges: 24000
       max_edges_per_atom: null
       max_atoms: null
       min_covalent_ratio: null
       drop_isolated: false
       drop_disconnected: true
       max_translation_forces_rmse: 0.01
       max_rotation_forces_rmse: 1.0e-4
       max_forces_stress_residual: 1.0e-6
       max_forces: null
       max_energy_per_atom: null
       max_stress: null

* ``max_atoms`` and ``max_edges`` count the full structure, including directed
  edges as stored. They do not truncate atoms or edges.
* ``max_edges_per_atom`` rejects a graph if any atom exceeds the specified
  directed neighbor count.
* ``min_covalent_ratio`` bounds :math:`r_{ij}/(R_i+R_j)` from below for every
  pair, using the ASE covalent radii of the two elements. For example, ``0.5``
  rejects a structure if any distance is less than 50% of its pair's radius sum.
  Nonzero-shift periodic self images count. Graphs without edges pass this bound.
  The graph cutoff must cover the largest pair threshold for the dataset's elements.
* ``drop_isolated: true`` rejects a multi-atom structure if any atom has no
  neighbor within the graph cutoff. Single-atom structures pass this filter.
  Nonzero-shift periodic images count as neighbors.
* ``drop_disconnected`` rejects multi-atom structures with more than one
  connected component in the cutoff graph, even if every atom has neighbors.
  Periodic bonds connect their two sites in the input cell.
* ``max_translation_forces_rmse`` bounds the minimum force correction required
  for zero net force in each connected component, including periodic and
  single-atom components. For :math:`N` atoms the metric is
  :math:`[\sum_C |\sum_{i\in C}\mathbf F_i|^2/(3N |C|)]^{1/2}` in
  eV/Angstrom. For a connected graph it is the norm of the mean force divided
  by :math:`\sqrt{3}`. Values equal to the bound pass. Missing or zero-weight
  force labels skip this rule; ``null`` disables it. Labels are not modified.
* ``max_rotation_forces_rmse`` bounds the force component incompatible with an
  independently rotatable, finite fragment, in eV/Angstrom. Finite fragments
  are unwrapped across cell boundaries. Components with periodic winding and
  single atoms contribute zero. The squared Cartesian force corrections are
  summed over fragments and divided by :math:`3N` for the entire structure
  before taking the square root. Net translation is not included. Structures
  without a positive-weight force label skip this rule. Set it to ``null`` to
  disable it independently of ``drop_disconnected``.
* ``max_forces`` bounds the largest atomic force norm in eV/Angstrom.
* ``max_forces_stress_residual`` bounds the Frobenius norm of the stress
  mismatch with the force virial in eV/Angstrom^3, not the stress magnitude.
  It applies to configurational stress (ASE tensile-positive convention) for
  a short-range energy without explicit cell terms. Stress components
  undetermined by the periodic cutoff graph are projected out; any component
  winding in three independent directions leaves the total stress unconstrained.
  Nonperiodic structures, zero-volume cells and records without positive-weight
  force and stress labels skip this rule. Values equal to the bound pass.
  Set it to ``null`` to disable it independently of the force thresholds.
* ``max_energy_per_atom`` bounds signed total energy divided by the atom count,
  in eV/atom, without subtracting atomic reference energies.
* ``max_stress`` bounds the Frobenius norm of the full stress matrix in
  eV/Angstrom^3.

The maximum energy, force norm and stress bounds require cached labels and weights. Nonfinite or zero-weight
labels fail the bound. Missing fields or an empty selection raise an error.
Edgeless reference atoms pass using the shard count index alone. Other filters
read the required fields with CPU readers. Connected bulk structures with three
independent periodic winding directions need no rotational or stress projection.
In distributed training, ranks scan
disjoint ranges and exchange a bit-packed selection mask. All ranks retain the
same ordered selection in memory and reuse it each epoch.

Filters support disk and ``memory`` caches. ``on_the_fly`` requires preparing a
completed cache first. Only training is filtered; validation and test traverse
their complete splits. Filters do not invalidate full-dataset statistics.

Epoch sampling
--------------

Each loader sets ``global_batch`` across all ranks. Increasing the number
of devices reduces the work per device without changing the number of steps.

.. code-block:: yaml

   dataset:
     train_dataloader: {global_batch: 512, shuffle: true, drop_last: true}
     valid_dataloader: {global_batch: 64, shuffle: false, drop_last: false}
     test_dataloader: {global_batch: 64, shuffle: false, drop_last: false}

For cached graphs, shuffled training spreads large structures across a
window of 32 full batches. Within a batch, ranks share the work according
to both atom and directed-edge counts. The number of graphs per rank can
vary. Without cached sizes, ranks receive nearly equal graph counts.

``drop_last`` defaults to ``false`` independently for training, validation and
test. With 11 graphs, a global batch of 5 and three ranks, the default
produces batches of 5, 5 and 1. Ranks without work use a zero-weight copy.
With ``drop_last: true``, only the two full batches remain. No samples carry
over into the next epoch. Statistics always use the complete original splits.

A full checkpoint (``save_weights_only: false``) restores completed batches,
per-rank random states and accumulated training errors. Prefetched batches
do not advance the checkpoint. Keep the dataset, source order, repeats,
seed, shuffle setting, world size, global batch and tail policy unchanged.
Keep ``trainer.limit_train_batches: 1.0`` and ``trainer.overfit_batches: 0``.

Augmentation
------------

``dataset.filter.augmentation`` accepts a name or list; ``null`` and ``[]`` disable it.
Transformations act only on training samples and preserve cached graphs.

* ``spin_rotation`` applies a uniform global rotation to
  ``initial_noncollinear_magmoms`` and ``noncollinear_magnetic_forces``.
* ``time_reversal`` randomly reverses both properties together.

Rotations are global per structure, preserving exchange interactions. For a SOC
architecture trained on non-SOC data, spin rotation samples the independent spin
symmetry; standard e3nn also needs time reversal. The explicit non-SOC
architecture already enforces both symmetries. For zero-field SOC data, standard
e3nn uses time reversal; the complete time-reversal architecture needs neither
augmentation.

Properties
----------

A mapped property reads only the named field. A null mapping disables the
field. Unmapped properties use their canonical names and known ASE aliases.
No calculator is executed while reading labels. Absent or ``None`` labels receive
zero weight; supplied labels must be finite. Invalid shapes, negative weights,
non-integer fidelities and corrupt records raise errors.

``per-system`` stores one value per structure; ``per-atom`` stores one per atom.
``per-edge`` follows ``edge_index`` and periodic images. ``per-pair`` includes all
ordered atom pairs, including self pairs, in ``i * N + j`` order. Hessians use
``(N**2, 3, 3)`` independently of cutoff. Edge and pair labels belong in
``atoms.info``. Batches concatenate entries without adding inter-structure pairs.

Periodic and non-periodic structures may share training batches. Physical cells
and PBC are preserved, including zero cells. Stress requires a periodic direction
and a nonsingular cell; omit stress or set its weight to zero otherwise.
Non-periodic structures still contribute energy and forces. The ASE calculator
raises ``PropertyNotImplementedError`` for undefined stress.

For TorchSim boundary-condition requirements, see :doc:`../torchSim`.

Example
-------

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: dataset
