Command-line reference
======================

Use ``COMMAND --help`` for flags. The two training commands use
`Hydra <https://hydra.cc/docs/intro/>`__; invoke them in the directory
containing the YAML, for example ``tace-train -cn tace.yaml --cfg job``.
The `installed entry points <https://github.com/xvzemin/tace/blob/main/pyproject.toml>`__
are listed below.

Script Overview
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Command
     - Purpose
   * - ``tace-train``
     - Standard training, including generic EQX and joint AOTInductor training
   * - ``tace-fast-train``
     - Train with a Foundation model-specific or regional plan, or the OAM-v2 capture schedule
   * - ``tace-eval``
     - Predict from structures or cached graph shards
   * - ``tace-export-train``
     - Export an editable model for training or transfer
   * - ``tace-export-eval``
     - Export state-dict, full-model, or AOTI inference artifacts
   * - ``tace-export-lammps``
     - Export eager or AOTI-backed LAMMPS ML-IAP artifacts
   * - ``tace-compile``
     - Alias for ``tace-export-eval``
   * - ``tace-split``
     - Split an ASE-readable dataset into train/validation/test files
   * - ``tace-finetune``
     - Generate a fine-tuning and LoRA configuration
   * - ``tace-export-elements``
     - Export a model with the requested element vocabulary
   * - ``tace-convert-lora``
     - Merge trained LoRA parameters into the base model
   * - ``tace-convert-cgtp``
     - Replace supported CGTP convolution implementations (not a model basis conversion)
   * - ``tace-update``
     - Update model statistics such as atomic energies, scale, and shift
   * - ``tace-average``
     - Average parameters from models with identical architectures
   * - ``tace-plot-diatom``
     - Plot energy and force curves for every homonuclear pair in a model
   * - ``tace-clean``
     - Remove standard training outputs from the current directory

Evaluate a dataset
------------------

.. code-block:: bash

   tace-eval -m TACE-OAM-7M -i structures.xyz -o predictions.xyz --device cpu

``tace-eval``, ``tace-export-eval`` and ``tace-export-lammps`` accept
``--conv-weights spline``, ``--conv-weights sample`` or a YAML path.
See the :ref:`export workflow <conv-weights-tutorial>`.

.. _eval-neighbor-lists:

Evaluation neighbor lists
~~~~~~~~~~~~~~~~~~~~~~~~~

For raw structures, ``--nl_backend`` selects a :doc:`neighbor_list` backend
and ``-b`` sets the inference batch size. Cached graph shards can be passed
as a quoted pattern, e.g. ``-i 'graphCache/test0_shard*.lmdb'``; this reuses
their stored neighbor lists. Use graphs built with the model's cutoff.

Diatomic energy and force curves
--------------------------------

.. code-block:: bash

   tace-plot-diatom -m TACE-OAM-7M

The command writes one PNG per element in the model. For example:

.. figure:: /figures/diatom_Si-Si.png
   :alt: Predicted energy and radial force of a silicon dimer versus separation.
   :width: 95%

   ``diatom_Si-Si.png`` — total energy (eV) and force on the second Si atom
   along the bond (eV/Å). These are model predictions, not DFT labels.

Other common commands
---------------------

.. code-block:: bash

   tace-split -i dataset.xyz -n 800 100 100 -s 42
   tace-export-elements -m TACE-OAM-7M -e H C O -o HCO.pt
   tace-average -m epoch-90.ckpt epoch-95.ckpt epoch-100.ckpt -e 0

Use :doc:`checkpoint` for model export, :doc:`finetune` for LoRA and atomic
reference energies, and :doc:`conversion` for spherical ↔ Cartesian model
conversion. ``tace-clean`` removes generated outputs **including checkpoints**
from the current run directory; run it only if you intend to discard them.

.. _conv-weights-options:

Inference convolution weights
-----------------------------

Pass a separate YAML file to ``--conv-weights``; these are not training
configuration keys.

.. list-table::
   :header-rows: 1

   * - Key
     - Meaning
   * - ``type``
     - ``spline`` or ``sample``.
   * - ``segments_per_angstrom``
     - Positive grid density. Defaults to 32 for ``spline``, 16 for ``sample``.
   * - ``num_channels``
     - Positive number of hidden channels selected per interval. Only for ``sample``; default 7, capped at the available width.
   * - ``validate.structures``
     - ASE-readable frames, relative to the YAML file. Omit the entire ``validate`` block for fixed resolution.
   * - ``validate.force_mae``, ``validate.force_max``
     - Limits on mean or maximum absolute Cartesian force-component differences in eV/Å over the validation set.
   * - ``validate.energy_mae_per_atom``
     - Limit on the mean absolute difference of structure energies per atom in eV.
   * - ``validate.stress_mae``
     - Limit on the mean absolute stress-component difference in eV/Å³.

With validation, set at least one limit and use a model that produces the
corresponding properties. An unsuccessful attempt doubles the grid density
and, for ``sample``, adds two selected channels. Export fails after four
unsuccessful resolutions. For large element vocabularies the spatial
contribution can be tabulated before element conditioning instead of storing
a full bank for every ordered pair. Use ``tace-export-elements`` to export a
smaller element vocabulary when only a few species are needed.
