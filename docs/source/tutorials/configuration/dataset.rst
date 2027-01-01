Dataset
=======

For one file, follow :ref:`Use your own structures <training-data>`.
Use named sources to sample datasets at different rates or report their
errors separately.

.. _training-named-sources:

Sources and heads
-----------------

A **source** selects files and labels. A **fidelity** selects a prediction
head and its energy references. Here AIMD and rattled structures share
a head but have separate validation results:

.. code-block:: yaml

   dataset:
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
         repeats: 2
       oc25:
         train: oc25/train
         valid: oc25/val
         keys: {stress: null}

   model:
     config:
       fidelity:
         - {name: omat24, atomic_numbers: auto}
         - {name: oc25, atomic_numbers: auto}

Replace ``sources.default`` in the :ref:`training example <first-fit>`.
Omit ``fidelity`` for a single head. With multiple heads it defaults to
the source name. Each split accepts a file, a directory or a flat list of paths.

.. dropdown:: File formats and split selection

   ``reader: auto`` recognizes ASE files, SQLite and ASE-LMDB. You can also
   select ``ase``, ``ase_db`` or ``aselmdb`` explicitly. TACE searches directories
   recursively and reads tar, compressed tar and ZIP files in archive order.
   Use ``data.tar.gz/train`` to select a directory inside an archive.

   Choose at most one validation method per source:

   * ``valid``: separate files. Remove an inherited ``valid_ratio`` or set it to ``null``.
   * ``valid_ratio``: hold out a fraction using ``dataset.split_seed`` before filtering.
   * ``valid_index``: distinct zero-based indices, one per line. The rest go to
     training unless you supply a disjoint ``train_index``.

   Without validation, choose a scheduler that does not require validation
   metrics. ``train_limit`` applies before splitting. ``valid_limit``,
   ``test_limit`` and ``diatoms_limit`` keep the first N records of each input.

.. _published-datasets:

Published datasets
------------------

See :ref:`foundation-datasets` for sizes and levels of theory.
Preview the sources, then download the files:

.. code-block:: bash

   tace-dataset OC20 --root /data --yaml
   tace-dataset OC20 --root /data --download

Copy ``dataset.sources`` and ``model.config.fidelity`` into ``tace.yaml``.
Keep the generated readers. Training does not download data or infer the
reader from a directory name.

.. dropdown:: Downloads and release-specific splits

   Pass several names to combine sources, for example
   ``tace-dataset OMol25 OPoly26 --root /data --yaml``.
   Use ``--links`` to list URLs and paths. Downloads resume from ``.part`` files
   under ``/data/<dataset>/dataset`` and check published hashes when available.
   The generated YAML selects training and validation only.

   * **OC20** includes 20M, MD, mAds and Slabs. Add ``--rattled`` for Rattled.
     The four validation sets stay separate. The reader keeps raw energies and forces.
   * **OC22** uses S2EF-Total LMDB. Only open files from the trusted release.
   * **OMat24** separates AIMD and rattled data. **OC25**, **OMC25** and
     filtered **ODAC25** use their published splits.
   * **OMol25** and **OPoly26** use separate readers and report separate errors.
   * **PFT** uses supercell Hessians (eV/Å²) and imposes zero forces and stress
     at equilibrium. It ignores energy and the Phonopy test archive.
     Exclude benchmark overlaps before fine-tuning.
   * **MAD2.0** uses r²SCAN Extended XYZ. Missing stress stays unlabelled.
     Test data, PBE, MADBench and rejected frames are not training sources.

.. dropdown:: sAlex, MPtrj and MatPES

   sAlex reads ASE-LMDB. MPtrj uses ``train/mptraj_all.xyz`` or the original
   JSON, without creating a validation split. JSON uses uncorrected total
   energies and converts VASP stress from kbar to ASE units. For JSON only:

   .. pip-install:: mptrj

   `MatPES 2025.3 <https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3>`__
   uses the official train and validation splits for ``matpes_pbe`` and
   ``matpes_r2scan``. The reader streams Parquet from
   ``/data/MatPES/dataset/2025.3/`` and converts VASP stress from kbar to ASE units.
   To read these files:

   .. pip-install:: matpes

.. dropdown:: RD11E: convert molecular labels before training

   The `RD11E release <https://huggingface.co/datasets/DeepPrinciple/reactnexus-rd11e>`__
   provides individual structures in ``points/`` and reaction triplets in
   ``reactions/``. The reactant, transition state and product share one atom
   order, charge and spin multiplicity. Keep each triplet in a single split.
   The Parquet viewer contains only a sample of the points.

   Convert the original HDF5 records to a supported input format before training.
   Use nonperiodic structures without stress labels. With ``Hartree`` and ``Bohr``
   from ``ase.units``, the field mapping is:

   .. list-table::
      :header-rows: 1

      * - RD11E
        - TACE
        - Value
      * - ``geometry``
        - ``positions``
        - Unchanged (Å)
      * - ``charge``
        - ``total_charge``
        - Molecular charge in elementary charges
      * - ``mult``
        - ``total_spin``
        - Multiplicity :math:`2S+1` (1 for singlets, 2 for doublets)
      * - ``E``
        - ``energy``
        - ``E * Hartree`` (eV)
      * - ``F``
        - ``forces``
        - ``F * Hartree`` (eV/Å); the source already uses Å

   The `paper (Table S1) <https://arxiv.org/html/2610.38236v2>`__
   reports Hessians for a subset of structures. The published HDF5 schema
   does not specify a Hessian field or its units. For separately supplied
   Cartesian energy Hessians, convert Hartree/Å² with ``H * Hartree`` or
   Hartree/Bohr² with ``H * Hartree / Bohr**2`` to obtain eV/Å².
   Omit missing labels, including a scalar NaN in ``F``, instead of filling
   them with zeros.

Labels and metrics
------------------

Set ``dataset.keys`` to map :doc:`properties <../reference/properties>`.
Source keys take precedence. A named key reads only that field; ``null``
disables it. Missing labels have zero weight. Supplied labels must be finite.

* Use ``loss_weights`` to change a source's contribution to each loss, not
  the number of samples.
* Use ``l2mae_free_forces`` to exclude fixed atoms. The Boolean ``fixed``
  mask records explicit flags, fully constrained ASE atoms and sites with
  no movable axis in ``move_mask``. It does not depend on tags or zero the forces.
* Omit stress or give it zero weight without a periodic direction and a
  nonsingular cell. Nonperiodic structures still contribute energy and forces.

.. dropdown:: Charge, spin and pair labels

   ``total_charge`` and ``total_spin`` are float64 scalars per structure.
   The default reader also accepts ``charge`` and ``spin``, not per-atom arrays.
   Missing values use 0 with weight 0. A singlet has multiplicity 1.
   Discrete embeddings convert to indices only at lookup.

   Store edge and pair labels in ``atoms.info``. Edges follow ``edge_index``
   and periodic images. Hessians contain all ordered pairs, including self
   pairs, as ``(N**2, 3, 3)`` in ``i * N + j`` order, independent of the cutoff.

.. dropdown:: How to read validation errors

   ``val/omat_aimd/forces_mae`` covers one source,
   ``val/fidelity/omat24/forces_mae`` covers both OMat24 sources and
   ``val/forces_mae`` covers all heads. MAE and RMSE pool valid components
   across batches and ranks before dividing by the count. They do not
   average source metrics.

.. _graph-storage:

Graph storage
-------------

.. container:: tace-choices

   Graphs

   ``memory``
      Build once in RAM for small datasets.

   ``lmdb``
      Reuse compressed graphs across runs.

   ``on_the_fly``
      Rebuild neighbors for each batch.

For a disk cache, set these fields under ``dataset``:

.. code-block:: yaml

   dataset:
     storage_mode: lmdb
     shard_dirs: [graphCache]
     neighborlist_backend: alchemiops
     graph_device: null
     graph_batch_size: 256

Each source can override ``shard_dirs``. A matching cache loads before the
raw files are opened. **Use a fresh cache if files change in place.**
On CUDA, ``on_the_fly`` requires ``num_workers: 0`` in every loader.

.. dropdown:: Devices, workers and precision

   The default :doc:`neighbor list <../reference/neighbor_list>` uses
   float64 on CUDA or CPU. Offline builds use all visible GPUs or CPU.
   Set ``graph_device`` to ``cpu``, ``cuda:0`` or a device list to choose.
   ``graph_batch_size`` is per device. ``graph_workers`` controls CPU
   preprocessing, not GPU count.

   In distributed runs, rank zero builds the shared disk cache. In-memory
   and online builds default to the current device. Geometry, labels and
   floating weights stay in float64. Graph indices and lattice shifts are integers.

   ``cache_size`` counts decoded samples per worker. Set it to zero to disable
   that cache. Formats without indexed access may need staging space under
   ``record_cache_dir`` (default ``shard_dirs[0]/records``).

.. dropdown:: Reuse or copy completed shards

   Keep all files in a shard together, including ``frames.zst`` when present.
   The cutoff, required labels and stored fidelity indices must match.

   .. code-block:: yaml

      dataset:
        storage_mode: lmdb
        sources:
          bulk:
            reader: graph
            train: [/ssd/train-a, /ssd/train-b]
            valid: /ssd/valid

   Copy a split and verify each graph. Repeat the command to resume:

   .. code-block:: bash

      python -m tace.dataset.io.cache --source /hdd/train --destination /ssd/train

.. dropdown:: Custom batching rules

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

Statistics and references
-------------------------

TACE calculates statistics on the original training split, before filtering,
repetition or augmentation. Each head has one entry in ``statistics.yaml``.
Fine-tuning and resuming reuse the model statistics.

For a registered head, omit ``atomic_energy`` to use its isolated-atom table.
``atomic_numbers: auto`` selects the union of its training and validation
elements. Restricted heads require a finite, nonzero reference for every
selected element. They never fit missing values.

.. dropdown:: Energy offsets and custom heads

   TACE adds the sum of the atomic references to the learned energy.
   ``shift_type: mean_delta_energy_per_atom`` uses the mean of
   ``(energy - reference_sum) / num_atoms`` over labelled training structures
   in the head. This is one shift per head.

   To override a table or define a custom head, set ``atomic_energy`` to a
   mapping by atomic number or symbol, or to ``{file: references.yaml, key: energies}``.
   A list in the file is indexed by atomic number and requires an element list.
   For charge-resolved values, TACE selects charge zero. Only unrestricted
   custom heads without reference values fit offsets from training energies.

.. dropdown:: Reference states by dataset

   The heads ``oc20``, ``oc22``, ``omat24``, ``oc25``, ``omol25_opoly26``, ``omc25``,
   ``odac25``, ``sAlex_MPtrj``, ``matpes_pbe``, ``matpes_r2scan`` and ``mad2_0`` include
   neutral isolated-atom energies in eV. Each MatPES head uses the 89 references
   from its own `isolated-atom table <https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3/atoms>`__.

   For ``omol25_opoly26``, each generated atom has ``total_charge = 0`` and
   ``total_spin = 2S + 1``, the neutral Hund multiplicity (H: 2, O: 3, Fe: 5).
   Training and validation use the same reference state. These values follow the
   `neutral-atom convention <https://docs.deepmodeling.com/projects/deepmd/en/stable/model/train-energy.html>`_,
   not a scan over spin states. Molecular records keep their own charge and multiplicity.

   For ``mad2_0``, keep ``keys.energy: total_energy``. The reference table uses
   the 102 non-spin-polarized r²SCAN monomers in the training split. Subtracting
   their sum gives the published ``atomization_energy``. The separately downloaded
   spin-polarized reference file corresponds to ``atomization_energy_sp`` instead.

.. dropdown:: Statistics batch size

   ``statistics_dataloader.global_batch`` is shared across statistics devices.
   Workers default to zero. Prefetching increases host memory use per device.
   ``misc.device: auto`` uses CUDA when allowed. For disk caches, ``cuda`` uses
   all visible GPUs and ``cuda:0`` selects one. Reductions use float64.

Training filters
----------------

Filters select whole training graphs. They do not change statistics,
validation, test or cached labels. Enable them on a completed disk or
in-memory cache, not with ``on_the_fly``.

.. code-block:: yaml

   dataset:
     filter:
       enabled: true
       max_edges: 24000

Enabled filters also check connectivity and force consistency by default.
An isolated reference atom with no periodic neighbor always passes.
A one-site crystal with periodic neighbors follows the usual checks.

.. dropdown:: Graph size, connectivity and label limits

   * ``max_atoms`` and ``max_edges`` count atoms and directed edges per graph.
     ``max_edges_per_atom`` limits the largest neighbor count.
   * ``min_covalent_ratio`` bounds :math:`r_{ij}/(R_i+R_j)` from below using
     ASE radii. Include periodic images and choose a cutoff that covers
     the largest threshold.
   * ``drop_isolated`` rejects multi-atom graphs with a site lacking neighbors.
     ``drop_disconnected`` rejects graphs with multiple connected components.
   * ``max_energy_per_atom`` bounds the signed energy before reference subtraction.
     ``max_forces`` and ``max_stress`` bound the largest force norm and stress
     Frobenius norm. These limits require finite, positive-weight labels.

.. dropdown:: Translation, rotation and stress consistency

   These checks skip missing or zero-weight labels. Set a threshold to
   ``null`` to disable the check.

   * ``max_translation_forces_rmse`` bounds the correction for zero net force
     in each component :math:`C`, in eV/Å:
     :math:`[\sum_C |\sum_{i\in C}\mathbf F_i|^2/(3N |C|)]^{1/2}`.
   * ``max_rotation_forces_rmse`` bounds the RMS force correction for zero torque
     on unwrapped finite fragments, excluding translational corrections.
     The denominator is :math:`3N`. Periodic networks and single atoms
     contribute zero.
   * ``max_forces_stress_residual`` bounds the Frobenius norm of the mismatch
     between configurational stress and the force virial (eV/Å³). This assumes
     short-range energy without explicit cell terms. Only periodic cells with
     volume are checked. Unconstrained stress components are projected out.

.. dropdown:: Magnetic augmentation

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

.. _epoch-sampling:

Epoch sampling
--------------

``global_batch`` counts structures across all devices. TACE shuffles the
training draws once per epoch, then balances atoms and directed edges
across ranks. Each rank can receive a different number of structures.

.. code-block:: yaml

   dataset:
     train_dataloader: {global_batch: 512, shuffle: true, drop_last: true}
     valid_dataloader: {global_batch: 64, shuffle: false, drop_last: false}
     test_dataloader: {global_batch: 64, shuffle: false, drop_last: false}

``repeats`` multiplies training draws without copying graphs.
Validation, test and statistics ignore repeats. With ``drop_last: false``
(the default), 11 structures at batch size 5 give batches of 5, 5 and 1.
No samples carry over to the next epoch.

.. dropdown:: Batch by atom count or add a fixed number of examples per step

   Set ``global_batch: null`` and ``global_max_atoms: 52000`` to use an atom
   budget. The next structure starts a new batch if it would exceed the
   budget. A structure larger than the budget raises an error. Only the
   last underfilled batch can be dropped. This does not limit edges or memory.

   With a structure count instead, add ``extra_per_batch: 2`` to a separate
   source to draw two extra structures per global step. This source cycles
   independently and needs at least two eligible structures. Do not combine
   it with repeats or diatom files. The main pool determines epoch length.

.. dropdown:: Isolated atoms and diatoms

   .. code-block:: yaml

      dataset:
        isolated_atoms: {omat24: {repeats: 640}, oc25: 0.01}

   ``{repeats: 640}`` draws each element 640 times per epoch, independently
   of source repeats. A plain integer counts element sets. A fraction like
   ``0.01`` targets 1% of the original structures, rounded to a whole set
   or a partial set for small targets. Integer and fractional pools are
   shared in proportion to source sizes before applying source repeats.

   Each atom uses the head's reference energy and zero forces in a 20 Å box.
   The box is periodic with zero stress only when the first graph in each
   training source for that head is fully periodic. Otherwise stress is absent.

   Validation evaluates every enabled element once. The separate
   ``val/<head>.isolated/energy_mae`` and RMSE do not affect validation totals,
   loss or model selection.

   Set ``diatoms: pairs.xyz`` on a training source. ``diatoms_repeats`` multiplies
   its pair count before source repeats. Both reference pools bypass filtering,
   test and statistics. Dimers in ordinary files follow the usual filters.

.. dropdown:: Dataset settings in the training example

   .. yaml-config:: ../../../../examples/train/TACE/tace.yaml
      :path: dataset
