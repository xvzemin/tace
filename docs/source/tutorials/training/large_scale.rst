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

The log reports errors for ``matpes_pbe`` and ``matpes_r2scan`` separately.
``All`` pools their labeled components before computing MAE and RMSE.

Sources and heads
~~~~~~~~~~~~~~~~~

A **source** defines the files, splits and sampling. A **head** represents
one level of theory. Set each source's ``fidelity`` to the matching head name
in ``model.config.fidelity``.

.. yaml-config:: ../../../../examples/train/TACE/tace-mh.yaml
   :path: model.config.fidelity

.. yaml-config:: ../../../../examples/train/TACE/tace-mh.yaml
   :path: dataset

``default: null`` removes the inherited HEA25 source. Both MatPES sources
use the official training and validation splits.

.. dropdown:: Adapt the example to your own data

   Replace the MatPES entries with :ref:`your own files <training-data>`
   and head names. Sources with the same ``fidelity`` share a head.

   * ``repeats: 2`` samples a source twice per training epoch.
   * ``loss_weights: {forces: 2.0}`` changes how strongly its force labels
     affect the :doc:`loss <../configuration/loss>`, not how often they are sampled.
   * Compare ``val/<source>/forces_mae``, ``val/fidelity/<head>/forces_mae``
     and ``val/forces_mae`` for source, head and overall errors.

.. _published-datasets:

Registered datasets for uMLIP development
-----------------------------------------

For :ref:`registered datasets <foundation-datasets>`, preview the configuration
with ``--yaml`` and download the data with ``--download``:

.. code-block:: bash

   tace-dataset OC20 --root ~/dataset --yaml
   tace-dataset OC20 --root ~/dataset --download

Replace the sources and ``model.config.fidelity`` in ``tace-mh.yaml`` with
the generated entries. Keep ``default: null``. To combine datasets, pass
multiple names, e.g. ``tace-dataset OMol25 OPoly26 --root ~/dataset --yaml``.

.. dropdown:: Dataset splits

   The generated YAML uses training and validation data only.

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

   * **MatPES:** PBE and r²SCAN each have their own
     `isolated-atom table <https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3/atoms>`__.
   * **OMol25 and OPoly26:** generated atoms use ``total_charge = 0`` and
     the `neutral Hund multiplicity <https://docs.deepmodeling.com/projects/deepmd/en/stable/model/train-energy.html>`__
     (H: 2, O: 3, Fe: 5). Molecules keep their own charge and multiplicity.
   * **MAD2.0:** keep ``keys.energy: total_energy``. The reference energies
     are for non-spin-polarized r²SCAN atoms, matching ``atomization_energy``
     rather than ``atomization_energy_sp``.

Other pretraining data
----------------------

Convert the `RD11E HDF5 files <https://huggingface.co/datasets/DeepPrinciple/reactnexus-rd11e>`__
to a :ref:`supported input format <training-data>` before training.
Keep each reactant, transition state and product in the same split.

.. dropdown:: RD11E field mapping and units

   Use nonperiodic structures without stress labels. The conversions below
   use ``Hartree`` and ``Bohr`` from ``ase.units``.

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

   The `paper (Table S1) <https://arxiv.org/html/2610.38236v2>`__ reports
   Hessians for a subset. Check their units before conversion to eV/Å²:
   use ``H * Hartree`` for Hartree/Å² or ``H * Hartree / Bohr**2`` for
   Hartree/Bohr². Omit missing labels, including scalar NaN forces.
