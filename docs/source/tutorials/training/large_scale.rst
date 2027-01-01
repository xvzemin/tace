.. _large-scale-training:
.. _train-foundation-models:

How to train foundation and multi-head models
=============================================

.. _training-named-sources:

Multi-head training with MatPES
-------------------------------

Train one model on the PBE and r²SCAN calculations in
`MatPES 2025.3 <https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3>`__.
The two heads share the same TACE architecture but use separate
isolated-atom energies and statistics.

Keep :download:`examples/train/TACE/tace-mh.yaml <../../../../examples/train/TACE/tace-mh.yaml>`
beside :download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`.
The multi-head example inherits the architecture, loss and training settings from ``tace.yaml``.
Install the Parquet reader:

.. pip-install:: matpes

From the repository root, download the data and start training:

.. code-block:: bash

   cd examples/train/TACE
   tace-dataset MatPES --root ~/dataset --download
   tace-train -cn tace-mh.yaml

Check the training and validation logs for ``Source: matpes_pbe`` and
``Source: matpes_r2scan``. The ``All`` section pools the labeled components
from both sources before computing MAE and RMSE.

Sources and heads
~~~~~~~~~~~~~~~~~

A **source** defines the files, splits and sampling. A **head** represents
one level of theory. Set each source's ``fidelity`` to the matching head name
in ``model.config.fidelity``.

.. yaml-config:: ../../../../examples/train/TACE/tace-mh.yaml
   :path: model.config.fidelity

.. yaml-config:: ../../../../examples/train/TACE/tace-mh.yaml
   :path: dataset

``default: null`` disables the inherited HEA25 source. Both MatPES sources
use their official training and validation splits and leave the test sets
unused. The reader converts VASP stress from kbar to eV/Å³. TACE caches the
graphs in ``graphCache/`` for subsequent runs.

.. dropdown:: Adapt the example to your own data

   Use the :ref:`standard input formats <training-data>` instead of
   ``reader: matpes``. Use your own head names and references in place of
   the MatPES ones. Registration is optional.

   * Several sources can share a head. Set the same ``fidelity`` on each.
     If omitted, it defaults to the source name in a multi-head model.
   * Set ``repeats: 2`` on one source to sample it twice per epoch without
     repeating validation. See :ref:`epoch-sampling` for batching.
   * For example, ``val/matpes_pbe/forces_mae`` covers one source,
     ``val/fidelity/matpes_pbe/forces_mae`` pools all sources for that head,
     and ``val/forces_mae`` covers the entire validation set.

.. _published-datasets:

Registered datasets for uMLIP development
-----------------------------------------

The catalog provides readers and reference energies for pretraining
universal machine learning interatomic potentials (uMLIPs).
See :ref:`foundation-datasets` for the systems and levels of theory.

Preview the sources and heads for another dataset before downloading:

.. code-block:: bash

   tace-dataset OC20 --root ~/dataset --yaml
   tace-dataset OC20 --root ~/dataset --download

Replace the MatPES sources and the ``model.config.fidelity`` list in
``tace-mh.yaml`` with the generated entries. Keep ``default: null``.
The reader maps fields and units, while the head name selects the reference
energies. For example, OMol25 and OPoly26 use separate readers but share
the ``omol25_opoly26`` head.

.. dropdown:: Downloads and release-specific splits

   Pass several names to combine sources, for example
   ``tace-dataset OMol25 OPoly26 --root ~/dataset --yaml``.
   Use ``--links`` to list URLs and paths. Downloads resume from ``.part`` files
   under ``~/dataset/<dataset>/dataset`` and check published hashes when available.
   The generated YAML selects training and validation only.

   * **OC20** includes 20M, MD, mAds and Slabs. Add ``--rattled`` for Rattled.
     The four validation sets stay separate. The reader keeps raw energies and forces.
   * **OC22** uses S2EF-Total LMDB. Only open files from the trusted release.
   * **OMat24** separates AIMD and rattled data. **OC25**, **OMC25** and
     filtered **ODAC25** use their published splits.
   * **PFT** uses supercell Hessians (eV/Å²) and imposes zero forces and stress
     at equilibrium. It ignores energy and the Phonopy test archive.
     Exclude benchmark overlaps before fine-tuning.
   * **MAD2.0** uses r²SCAN Extended XYZ. Missing stress stays unlabelled.
     Test data, PBE, MADBench and rejected frames are not training sources.

.. dropdown:: sAlex and MPtrj

   sAlex reads ASE-LMDB. MPtrj uses ``train/mptraj_all.xyz`` or the original
   JSON, without creating a validation split. JSON uses uncorrected total
   energies and converts VASP stress from kbar to ASE units. For JSON only:

   .. pip-install:: mptrj

Isolated-atom references
~~~~~~~~~~~~~~~~~~~~~~~~

Omit ``atomic_energy`` to use the table for the registered head.
The generated ``atomic_numbers: auto`` selects elements from that head's
training and validation sources. Missing references stop training.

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

Other pretraining data
----------------------

RD11E is not in the catalog. Convert it before using the
:ref:`standard source settings <training-data>`.

.. dropdown:: RD11E field mapping and units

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
