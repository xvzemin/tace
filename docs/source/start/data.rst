Data: what does TACE learn?
===========================

One training example is an **atomic structure**, not a single atom or bond.
The inputs are the elements and positions, plus the cell and boundary
conditions for periodic systems. In a standard potential, the model learns a
total energy for the structure. A reference force supplies extra information:
it tells the model how that energy changes when one atom moves,
:math:`\mathbf F_i=-\partial E/\partial\mathbf r_i`. For periodic data,
stress likewise constrains the energy response to strain. Train against the
labels your dataset actually contains.

Inspect a labeled structure
---------------------------

From the repository root, read one frame with `ASE <https://docs.ase-lib.org/>`__:

.. code-block:: python

   from ase.io import read

   atoms = read("example/data/BaTiO3.xyz", index=0)
   print(len(atoms), atoms.get_potential_energy())          # atoms, total eV
   print(atoms.get_forces().shape, atoms.get_stress().shape)

The frame contains 135 atoms: forces have shape ``(135, 3)`` in eV/Å and
ASE returns six stress components in eV/Å³. The energy is for the **whole
cell**, not per atom. If your file uses different label names, map them in
the training config as shown in :doc:`/guide/data`.

.. only:: html

   .. dropdown:: Explore the 59 BaTiO₃ structures

      Select a point or use the frame control. Arrows show projected reference
      forces at the same scale across frames. :download:`Download the XYZ <../../../example/data/BaTiO3.xyz>`.

      .. raw:: html

         <div id="batio3-explorer">
           <p role="status" aria-live="polite">The interactive preview requires JavaScript.</p>
           <div class="explorer-controls" hidden>
             <label>Frame <input type="range" min="0" step="1" value="0"></label>
             <label>View <select><option>Oblique</option><option>xy</option><option>xz</option><option>yz</option></select></label>
             <div style="display:flex;flex-wrap:wrap;gap:1rem">
               <svg viewBox="0 0 340 210" role="img" aria-label="Energy per atom versus maximum atomic force; select a point or use the frame control" style="flex:1 1 250px;min-width:0"></svg>
               <svg viewBox="0 0 260 210" role="img" aria-label="Projected atoms and reference force arrows for the selected structure" style="flex:1 1 220px;min-width:0"></svg>
             </div>
           </div>
         </div>

Choose a dataset before training
--------------------------------

If you just want a first run, the repository already contains
`BaTiO3.xyz <https://github.com/xvzemin/tace/blob/main/example/data/BaTiO3.xyz>`__
from `Allegro-pol <https://github.com/mir-group/allegro-pol>`__. It has
energies, forces and stresses; continue with :doc:`train`.
For a benchmark, **download the data first**, then run the corresponding
training YAML. The download scripts take no arguments. Run the commands
below from the root of the `TACE checkout <https://github.com/xvzemin/tace>`__.

.. list-table::
   :header-rows: 1

   * - Dataset and task
     - Command
     - Where to find the data
   * - `3BPA <https://doi.org/10.1021/acs.jctc.1c00647.s002>`__ — molecular energies and forces
     - ``python example/data/download_3BPA.py``
     - ``~/dataset/3BPA/``
   * - `CrN <https://gitlab.com/ivannovikov/datasets_for_magnetic_MTP>`__ — collinear magnetism
     - ``python example/data/download_CrN.py``
     - ``~/dataset/CrN/``
   * - `FeAl <https://gitlab.com/ivannovikov/datasets_for_magnetic_MTP>`__ — magnetic forces
     - ``python example/data/download_FeAl.py``
     - ``~/dataset/FeAl/``
   * - `Fe-DeepSpin <https://www.aissquare.com/datasets/detail?id=386&name=Fe-DeepSpin&pageType=datasets>`__ — noncollinear magnetism
     - ``python example/data/download_FeDeepSpin.py``
     - ``~/dataset/Fe-DeepSpin/``
   * - `HORM <https://www.kaggle.com/datasets/yunhonghan/hessian-dataset-for-optimizing-reactive-mliphorm>`__ — energies, forces and full Hessians
     - ``python example/data/download_HORM.py``
     - ``~/dataset/HORM/`` (``train.db``, ``valid.db``, ``test.db``)
   * - `MatPES <https://huggingface.co/datasets/materialyze/matpes>`__ — PBE and r²SCAN materials data
     - ``python example/data/download_MatPES.py``
     - ``~/dataset/MatPES/``, including ``atomic_energies.yaml``

For HORM only, install ``kagglehub>=1.0.2`` before running the script.
The scripts download the upstream data; training does not perform this step.

From download to training: 3BPA
-------------------------------

.. code-block:: bash

   python example/data/download_3BPA.py
   cd example/train/benchmark/3BPA
   tace-train -cn o3.yaml

The `3BPA benchmark paper <https://pubs.acs.org/doi/10.1021/acs.jctc.1c00647>`__
uses different temperatures to test extrapolation. The `3BPA config <https://github.com/xvzemin/tace/blob/main/example/train/benchmark/3BPA/o3.yaml>`__
reads ``~/dataset/3BPA/train_300K.xyz``. Use :doc:`/guide/mTACE` for CrN
and Fe-DeepSpin, :doc:`/guide/hip_tace` for HORM, or :doc:`/guide/data`
to point a config at your own files.
