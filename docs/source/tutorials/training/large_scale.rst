.. _large-scale-training:
.. _train-foundation-models:

How to train foundation and multi-head models
=============================================

.. _training-named-sources:

Step 1: Prepare the data
------------------------

Start in a directory containing
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`.
Choose a :ref:`registered dataset <published-datasets>` below or try the
two-head MatPES example.

.. tab-set::

   .. tab-item:: MatPES example
      :sync: large-matpes

      Save :download:`examples/train/TACE/tace-mh.yaml <../../../../examples/train/TACE/tace-mh.yaml>`
      beside ``tace.yaml``. It already defines the PBE and r²SCAN heads for
      `MatPES 2025.3 <https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3>`__.

      .. pip-install:: matpes

      .. code-block:: bash

         tace-dataset MatPES --root ~/dataset --download

   .. tab-item:: Custom selection
      :sync: large-custom

      Run one of the :ref:`dataset commands <published-datasets>` to generate
      ``sources.yaml``. To combine datasets, pass their names in **one** command:

      .. code-block:: bash

         tace-dataset OMat24 OMol25 OPoly26 --root ~/dataset --download --yaml > sources.yaml

      Save this as ``train.yaml`` beside ``tace.yaml`` and ``sources.yaml``:

      .. code-block:: yaml

         defaults:
           - tace
           - sources
           - _self_

         dataset:
           storage_mode: lmdb
           sources:
             default: null  # Remove the HEA25 source inherited from tace.yaml.

Step 2: Train the model
-----------------------

.. tab-set::

   .. tab-item:: MatPES example
      :sync: large-matpes

      .. code-block:: bash

         tace-train -cn tace-mh.yaml

      Check the validation errors for ``matpes_pbe`` and ``matpes_r2scan``.

   .. tab-item:: Custom selection
      :sync: large-custom

      .. code-block:: bash

         tace-train -cn train.yaml

      In the example above, OMol25 and OPoly26 share a head but report
      separate errors. OMat24 uses its own head.

.. dropdown:: How sources map to heads

   A **source** specifies files and splits. Its ``fidelity`` selects a
   **head** in ``model.config.fidelity``. Each head uses its own statistics
   and isolated-atom energies. ``atomic_numbers: auto`` selects elements
   from that head's training and validation data.

   .. yaml-config:: ../../../../examples/train/TACE/tace-mh.yaml
      :path: dataset

   .. yaml-config:: ../../../../examples/train/TACE/tace-mh.yaml
      :path: model.config.fidelity

   Change ``repeats`` to sample a source more often or ``loss_weights``
   to change its contribution to the :doc:`loss <../configuration/loss>`.
   ``All`` pools labeled components before computing MAE and RMSE.

.. _published-datasets:

Registered datasets
-------------------

.. container:: tace-directory tace-install-options

   .. container:: tace-section

      .. rubric:: :ref:`Materials <dataset-omat24>`

      * :ref:`OMat24 <dataset-omat24>`
      * :ref:`sAlex <dataset-salex>`
      * :ref:`MPtrj <dataset-mptrj>`
      * :ref:`MatPES 2025.3 <dataset-matpes>`
      * :ref:`PFT <dataset-pft>`

   .. container:: tace-section

      .. rubric:: :ref:`Adsorption <dataset-oc20-plus>`

      * :ref:`OC20++ <dataset-oc20-plus>`
      * :ref:`OC22 <dataset-oc22>`
      * :ref:`OC25 <dataset-oc25>`
      * :ref:`ODAC25 <dataset-odac25>`

   .. container:: tace-section

      .. rubric:: :ref:`Molecular systems <dataset-omol25>`

      * :ref:`OMol25 <dataset-omol25>`
      * :ref:`OPoly26 <dataset-opoly26>`
      * :ref:`OMC25 <dataset-omc25>`
      * :ref:`MAD-2.0 <dataset-mad2>`

Choose **Download** to fetch missing files or **Local files** to reuse
files under ``~/dataset``. Each command replaces ``sources.yaml``.
To combine datasets, list all names in one command as in **Custom selection**
above. Check the expected file paths with ``--links``:

.. code-block:: bash

   tace-dataset OMat24 --root ~/dataset --links

.. _dataset-omat24:

OMat24
^^^^^^

`OMat24 <https://huggingface.co/datasets/facebook/OMAT24>`__ separates
``omat_aimd`` and ``omat_rattle``. Both use the ``omat24`` head.
Set ``repeats`` on either source to change their sampling ratio.

.. dataset-commands:: OMat24

.. _dataset-salex:

sAlex
^^^^^

`sAlex <https://huggingface.co/datasets/facebook/OMAT24#salex-dataset>`__
uses the published ASE-LMDB training and validation splits.

.. dataset-commands:: sAlex

.. _dataset-mptrj:

MPtrj
^^^^^

`MPtrj <https://github.com/CederGroupHub/chgnet#dataset>`__ provides training
data only. Install the reader for the original JSON file:

.. pip-install:: mptrj

.. dataset-commands:: MPtrj

For MPtrj alone, hold out a validation set in ``train.yaml``:

.. code-block:: yaml

   dataset:
     sources:
       MPtrj: {valid_ratio: 0.1}

.. dropdown:: Train with sAlex and validate on its published split

   Generate both sources together and omit ``valid_ratio``.
   They share the ``sAlex_MPtrj`` head.

   .. code-block:: bash

      tace-dataset sAlex MPtrj --root ~/dataset --download --yaml > sources.yaml

.. _dataset-matpes:

MatPES 2025.3
^^^^^^^^^^^^^

`MatPES <https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3>`__
uses separate training and validation Parquet files for PBE and r²SCAN.
Each head has its own `isolated-atom references <https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3/atoms>`__.

.. pip-install:: matpes

.. dataset-commands:: MatPES

.. _dataset-pft:

PFT
^^^

`PFT <https://arxiv.org/abs/2601.07742>`__ supplies supercell Hessians
(eV/Å²) and zero forces and stress at equilibrium. TACE ignores the energy
and keeps the Phonopy test files out of training.

.. dataset-commands:: PFT

For PFT alone, replace ``loss.terms`` in ``train.yaml``:

.. code-block:: yaml

   loss:
     terms:
       - {type: mse_forces, weight: 5.0}
       - {type: mse_stress, weight: 0.5}
       - {type: mse_hvp_hessian, num_vectors: 1}

When mixing PFT with energy-labeled structures, keep the energy term and
add the Hessian term. Exclude any benchmark structures before fine-tuning.

.. _dataset-oc20-plus:

OC20++
^^^^^^

`OC20++ <https://arxiv.org/abs/2506.23971>`__ uses 20M, MD, mAds and
Slabs by default. TACE reports ID, OOD Ads, OOD Cat and OOD Both
separately. For supervision on mobile atoms only, replace ``mse_forces``
with ``mse_free_forces`` in ``loss.terms``.

.. dataset-commands:: OC20++

.. dropdown:: Include Rattled in training

   Add ``--rattled`` when generating the sources. The validation sets stay the same.

   .. code-block:: bash

      tace-dataset OC20++ --root ~/dataset --rattled --download --yaml > sources.yaml

.. _dataset-oc22:

OC22
^^^^

`OC22 <https://facebookresearch.github.io/fairchem/oc22/>`__ uses
S2EF-Total energies and forces. TACE reports the in-domain and out-of-domain
validation sets separately. Use only the trusted release for these LMDB files.

.. dataset-commands:: OC22

.. _dataset-oc25:

OC25
^^^^

`OC25 <https://facebookresearch.github.io/fairchem/oc25/>`__ uses the
training and validation sets for solvated catalysts. The reader loads
energies and forces without stress labels.

.. dataset-commands:: OC25

.. _dataset-odac25:

ODAC25
^^^^^^

`ODAC25 <https://facebookresearch.github.io/fairchem/odac25/>`__ uses the
**filtered** training and validation sets for gas adsorption.
The reader loads energies and forces without stress labels.

.. dataset-commands:: ODAC25

.. _dataset-omol25:

OMol25
^^^^^^

`OMol25 <https://facebookresearch.github.io/fairchem/omol25/>`__ uses
OMol-1 for training and OMol-0 for validation. The reader maps ``charge``
and ``spin`` to ``total_charge`` and ``total_spin``.

.. dataset-commands:: OMol25

To use charge and spin multiplicity in the model, add this to ``train.yaml``:

.. code-block:: yaml

   model:
     config:
       node_embedding: {type: element_charge_spin}

.. _dataset-opoly26:

OPoly26
^^^^^^^

`OPoly26 <https://arxiv.org/abs/2512.23117>`__ reads ``train`` and ``val``
from one archive. It uses the same charge and spin fields as
:ref:`OMol25 <dataset-omol25>`.

.. dataset-commands:: OPoly26

.. dropdown:: Train OMol25 and OPoly26 together

   .. code-block:: bash

      tace-dataset OMol25 OPoly26 --root ~/dataset --download --yaml > sources.yaml

   Both sources use the ``omol25_opoly26`` head. If you add isolated atoms,
   TACE uses neutral atoms with estimated ground-state multiplicities
   (H: 2, O: 3, Fe: 5).

.. _dataset-omc25:

OMC25
^^^^^

`OMC25 <https://facebookresearch.github.io/fairchem/omc25/>`__ uses
the published organic crystal splits. Keep the stress term in ``loss.terms``
to train on stress as well as energy and forces.

.. dataset-commands:: OMC25

.. _dataset-mad2:

MAD-2.0
^^^^^^^

`MAD-2.0 <https://archive.materialscloud.org/records/v2cas-xh553>`__
downloads the full release. The generated sources use only the r²SCAN
training and validation files. Keep ``keys.energy: total_energy`` to match
the non-spin-polarized atomic references.

.. dataset-commands:: MAD2.0

RD11E (manual conversion)
-------------------------

RD11E is not registered with ``tace-dataset``. Convert the
`RD11E HDF5 files <https://huggingface.co/datasets/DeepPrinciple/reactnexus-rd11e>`__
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
