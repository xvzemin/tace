Foundation models
=================

Pass a registered model name to a calculator, ``load_tace``, or the CLI
``--model`` option. TACE downloads and caches the weights on first use.
You can also download a model from
`Hugging Face <https://huggingface.co/xvzemin/tace-foundations/tree/main>`_
and pass the local file path instead.

Model selection
---------------

Start with ``TACE-OAM-L`` for the :doc:`CPU silicon example </tutorials/deployment/ase>`.
For a smaller model, try ``TACE-OAM-7M``; for a larger one, try
``TECE-OAM-RRA-1.0``. All three architectures support
:doc:`automatic CUDA execution <deployment/acceleration>`.

.. list-table::
   :header-rows: 1

   * - Architecture
     - OMat24
     - OAM
   * - TACE-L
     - ``TACE-OMat24-L``
     - ``TACE-OAM-L``
   * - TACE-7M
     - ``TACE-OMat24-7M``
     - ``TACE-OAM-7M``
   * - TECE-RRA
     - ``TECE-OMat24-RRA-1.0``
     - ``TECE-OAM-RRA-1.0``

.. _foundation-datasets:

Large-scale datasets
--------------------

.. list-table::
   :class: longtable
   :header-rows: 1
   :widths: 22 39 24 15

   * - Dataset
     - Systems
     - Level of theory
     - Size (M)
   * - `OMat24 <https://huggingface.co/datasets/facebook/OMAT24>`__
     - Inorganic crystals out of equilibrium
     - PBE(+U)
     - 100.82
   * - `sAlex <https://huggingface.co/datasets/facebook/OMAT24#salex-dataset>`__
     - Subsampled Alexandria crystal relaxations
     - PBE(+U)
     - 10.45
   * - `MPtrj <https://github.com/CederGroupHub/chgnet#dataset>`__
     - Materials Project crystal relaxations
     - PBE(+U)
     - 1.58
   * - `MatPES <https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3>`__ (2025.3)
     - Crystal ground states and molecular dynamics snapshots
     - PBE / r²SCAN
     - 0.425 / 0.379
   * - `PFT <https://arxiv.org/abs/2601.07742>`__
     - Crystal supercells with phonon Hessians
     - PBE
     - 0.00851
   * - `OC20++ <https://arxiv.org/abs/2506.23971>`__
     - Clean slabs, single and multiple adsorbates
     - RPBE
     - 229.05
   * - `OC22 <https://facebookresearch.github.io/fairchem/oc22/>`__ (S2EF-Total)
     - Oxide catalysts and adsorbates
     - PBE(+U)
     - 8.23
   * - `OC25 <https://facebookresearch.github.io/fairchem/oc25/>`__
     - Catalyst surfaces in explicit solvents
     - RPBE-D3
     - 7.40
   * - `OMol25 <https://facebookresearch.github.io/fairchem/omol25/>`__ (OMol-1)
     - Molecules, ions and metal complexes
     - :math:`\omega`\ B97M-V / def2-TZVPD
     - 139.84
   * - `OPoly26 <https://arxiv.org/abs/2512.23117>`__
     - Fragments of polymer systems
     - :math:`\omega`\ B97M-V / def2-TZVPD
     - 5.90
   * - `RD11E <https://huggingface.co/datasets/DeepPrinciple/reactnexus-rd11e>`__
     - Gas-phase reactions, transition states and reaction paths
     - :math:`\omega`\ B97X-D4 / def2-TZVPD
     - 130.33
   * - `OMC25 <https://facebookresearch.github.io/fairchem/omc25/>`__
     - Organic molecular crystals
     - PBE-D3
     - 24.87
   * - `ODAC25 <https://facebookresearch.github.io/fairchem/odac25/>`__ (filtered)
     - Gas adsorption in metal-organic frameworks
     - PBE-D3
     - 36.92
   * - `MAD-2.0 <https://archive.materialscloud.org/records/v2cas-xh553>`__
     - Molecules, clusters, solids and surfaces
     - r²SCAN / PBE
     - 0.842 / 0.081

Model download and cache
------------------------

Use the exact model name, including any version suffix. TACE treats paths
ending in ``.pt``, ``.ckpt`` or ``.pt2`` as local files.

.. code-block:: python

    from tace import load_tace

    model = load_tace("TACE-OAM-L", device="cuda", dtype="float32")

.. code-block:: bash

    tace-eval -m TACE-OAM-L -i structures.xyz
    tace-export-eval -m TACE-OAM-L --backend aoti --device cuda

The weights on `Hugging Face`_ are distributed under CC BY 4.0.
To use a registered name offline, place the downloaded file in
``~/.cache/tace/`` with its published filename, such as ``TACE-OAM-L.pt``
or ``TACE-OMAT24-L.pt``. To list registered names:

.. code-block:: python

    from tace.checkpoint.foundations import tace_foundations

    print(tace_foundations.list_models())

Achievements
------------

On **8 July 2026**, ``TECE-OAM-RRA-1.0`` ranked **first** on the Matbench
Discovery leaderboard by Combined Performance Score (CPS).

.. image:: ../../../figures/matbench_tece_rra.png
   :alt: Matbench Discovery top ten on 8 July 2026, with TECE-OAM-RRA-1.0 first by CPS.
   :width: 100%
