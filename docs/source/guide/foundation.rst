Pretrained models
=================

Pass a registered name directly to a calculator, ``load_tace`` or a CLI
``--model`` argument. :doc:`/start/predict` gives a first example.
The `model collection <https://huggingface.co/xvzemin/tace-foundations>`__
contains the weights and license.

Model Overview
--------------

TACE uses atomic cluster expansion; TECE additionally uses edge cluster
expansion. ``RRA`` denotes radial rotary complex attention. ``OMat24`` models are
trained on OMat24, whereas ``OAM`` models are subsequently trained on sAlex
and MPtrj.

.. list-table::
   :header-rows: 1
   :widths: 40 10 30 20

   * - Model
     - Size
     - Training data
     - Required TACE version
   * - ``TACE-OMat24-7M``
     - M
     - OMat24
     - ``>=0.2.0``
   * - ``TACE-OAM-7M``
     - M
     - OMat24 → sAlex + MPtrj
     - ``>=0.2.0``
   * - ``TECE-OMat24-RRA-1.0``
     - XL
     - OMat24
     - ``>=0.2.0``
   * - ``TECE-OAM-RRA-1.0``
     - XL
     - OMat24 → sAlex + MPtrj
     - ``>=0.2.0``
   * - ``TACE-OMat24-RRA-1.0``
     - XL
     - OMat24
     - ``==0.2.0``
   * - ``TACE-OAM-RRA-Preview``
     - XL
     - OMat24 → sAlex + MPtrj
     - ``==0.2.0``
   * - ``TACE-OMat24-L``
     - L
     - OMat24
     - ``>=0.2.0``
   * - ``TACE-OAM-L``
     - L
     - OMat24 → sAlex + MPtrj
     - ``>=0.2.0``
   * - ``TACE-v1-OMat24-M``
     - M
     - OMat24
     - ``==0.1.0``
   * - ``TACE-v1-OAM-M``
     - M
     - OMat24 → sAlex + MPtrj
     - ``==0.1.0``
   * - ``TACE-v1-LES-REICO-5-PdAgCHO``
     - M
     - REICO-5-PdAgCHO
     - ``==0.1.0``

Dataset Overview
----------------

.. list-table::
   :header-rows: 1
   :widths: 25 50 25

   * - Dataset
     - Domain and coverage
     - Level of theory
   * - `OMat24 <https://arxiv.org/abs/2410.12771>`_
     - Inorganic bulk materials; non-equilibrium structures and relaxation trajectories
     - PBE+U
   * - `sAlex <https://huggingface.co/datasets/facebook/OMAT24#salex-dataset>`_
     - Inorganic crystals; subsampled Alexandria relaxation trajectories
     - PBE+U
   * - `MPtrj <https://github.com/CederGroupHub/chgnet#dataset>`_
     - Inorganic crystals; Materials Project relaxation trajectories
     - PBE+U
   * - `MatPES PBE <https://matpes.ai/>`_
     - Inorganic materials; equilibrium structures and MD-sampled configurations
     - PBE, without Hubbard U
   * - `MatPES r²SCAN <https://matpes.ai/>`_
     - Inorganic materials; equilibrium structures and MD-sampled configurations
     - r²SCAN, without Hubbard U
   * - `REICO-5-PdAgCHO <https://github.com/HuGroup-shanghaiTech/REICO>`_
     - Heterogeneous catalysis; Pd-Ag catalysts and C/H/O-containing species
     - PBE+D3

Model Download and Cache
------------------------

Pass a registered model name directly to ``load_tace``, ``TACEAseCalc``,
``TACETorchSimCalc``, or a command's ``--model`` argument. The weights are
downloaded automatically and cached locally. Files ending in ``.pt``, ``.pth``,
``.ckpt``, or ``.pt2`` are loaded as local files instead.

.. code-block:: python

    from tace.lightning import load_tace

    model = load_tace("TACE-OAM-7M", device="cuda", dtype="float32")

.. code-block:: bash

    tace-eval -m TACE-OAM-7M -i structures.xyz
    tace-export-eval -m TACE-OAM-7M --backend aoti --device cuda

Names must match the registry exactly, including version suffixes such as
``TECE-OAM-RRA-1.0``. An unknown name raises an error and lists available models.

By default, all models are stored under::

    ~/.cache/tace/

If your network connection is unstable or restricted, you may manually
download the pretrained models from the
`TACE model collection on Hugging Face <https://huggingface.co/xvzemin/tace-foundations/tree/main>`_.
The model weights are distributed under CC BY 4.0.

For automatic loading, place the checkpoint directly under ``~/.cache/tace/``
using the filename expected by the registry. For example,
``TACE-OAM-7M`` uses ``~/.cache/tace/TACE-OAM-7M.pt``.
To list the registry keys supported by your installation:

.. code-block:: python

    from tace.foundations import tace_foundations

    print(tace_foundations.list_models())

For a release not listed in the registry, download its checkpoint from
Hugging Face and pass its local path as ``model`` to ``TACEAseCalc``.
