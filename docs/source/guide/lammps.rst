LAMMPS ML-IAP
=============

Use a CUDA-enabled `LAMMPS ML-IAP <https://docs.lammps.org/pair_mliap.html>`__
build and the Python environment in which TACE is installed. If you need
to build one, see :doc:`/install/lammps`. The following check uses the
`bundled periodic H/C/N cell <https://github.com/xvzemin/tace/tree/main/examples/lammps/md-cof>`__.

Check a single configuration
----------------------------

From the repository root, export an eager ML-IAP loader next to the structure:

.. code-block:: bash

   cd examples/lammps/md-cof
   tace-export-lammps -m TACE-OAM-7M --backend mliap --device cuda -o model-lammps.pt

Save the following as ``in.check`` in the same directory:

.. code-block:: text

   units metal
   atom_style atomic
   boundary p p p
   newton on
   read_data in-mzl.lammps-data
   pair_style mliap unified model-lammps.pt 0
   pair_coeff * * H C N
   thermo_style custom step atoms pe fmax
   thermo 1
   run 0

.. important::

   List the elements in ``pair_coeff`` in **LAMMPS atom-type order**, not
   model order. Here types 1, 2 and 3 are H, C and N. A different order
   assigns the wrong elements even if the input runs.

Start on one GPU:

.. code-block:: bash

   lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.check

For this 288-atom cell and the released 7M weights, step 0 should give
``PotEng`` ≈ −1986.38 eV and ``Fmax`` ≈ 0.26143 eV/Å (largest absolute
force component). ``run 0`` computes the forces without advancing the system.
The final ``0`` in ``pair_style`` disables lists centered on ghost atoms.
Keep ``newton on`` for this ML-IAP input.
Once this passes, adapt the supplied ``in.lmp`` for dynamics. Its original
input includes a minimization and **two million MD steps**; change the
model filename and run length before submitting it.

Compiled inference
------------------

For an AOTI loader, export **both** files on a compatible target:

.. code-block:: bash

   tace-export-lammps -m TACE-OAM-7M --backend aoti --device cuda \
     --aoti-package model-aoti.pt2 -o model-aoti-lammps.pt

Change the filename in ``pair_style`` to ``model-aoti-lammps.pt`` and repeat
the same check. LAMMPS reads the **loader** (``.pt``), not the raw ``.pt2``;
the compiled package must be accessible to it. LAMMPS supplies the neighbor
list for either loader.

Multiple GPUs
-------------

Use one MPI rank per GPU and a CUDA-aware MPI build. For two GPUs visible
on one node:

.. code-block:: bash

   mpirun -np 2 lmp -k on g 2 -sf kk -pk kokkos newton on neigh half -in in.check

For multiple nodes, use the scheduler's MPI launcher, make the loader and its
dependencies available to each rank, and set the GPU count per node according
to the `Kokkos launch guide <https://docs.lammps.org/Speed_kokkos.html>`__.
For supported regional distributed models, ``--backend regional-mpi``
exports a dedicated ML-IAP loader. The FP32 ``optimized`` (capacity)
and ``optimized-throughput`` loaders are **single-rank**, not MPI
replacements. See :ref:`execution-plans`.

.. dropdown:: Check MPI exchange with only one GPU

   Two ranks can share one visible GPU for a correctness check with the eager
   ML-IAP loader. ``-np 2`` sets the rank count; ``g 1`` sets the number of
   visible GPUs on the node. Compare the step-0 energy and force with the
   single-rank result above. This is not a two-GPU speed test.

   .. code-block:: bash

      CUDA_VISIBLE_DEVICES=0 mpirun -np 2 lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.check

To deploy frozen radial weights, pass ``--conv-weights spline``, ``sample``
or a YAML path when exporting the checkpoint. Alternatively, export a
previously validated ``.pt`` without repeating the option. See
:ref:`conv-weights-tutorial`.

.. dropdown:: Looking for the v0.2.4 USPEX example?

   That workflow called TACE **through LAMMPS ML-IAP**, not through a
   TACE–USPEX calculator. See the `archived v0.2.4 instructions
   <https://github.com/xvzemin/tace/blob/v0.2.4/docs/source/guide/uspex.rst>`__
   for the external setup. Use the commands above to export and test the potential.
