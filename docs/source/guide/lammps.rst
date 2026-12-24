LAMMPS ML-IAP
=============

Use a CUDA-enabled `LAMMPS ML-IAP <https://docs.lammps.org/pair_mliap.html>`__
build with the same Python environment as TACE. If you already have a
working build, go to the :ref:`single-configuration check <lammps-check>`.

.. _build-lammps:

Build LAMMPS
------------

Install the :ref:`Python dependencies for your CUDA version <install-mliap>`
in the TACE environment. Build LAMMPS with CUDA Kokkos, ``ML-IAP``,
``ML-SNAP`` and ``PYTHON``. The ``ML-IAP`` package requires ``ML-SNAP``
even when the model does not use a SNAP descriptor.

One MPI rank on one GPU does not require CUDA-aware MPI. For multiple ranks,
put the CUDA-aware MPI installation on your path **before** configuring.
If CMake finds a different MPI installation, specify its wrappers with
``-D MPI_C_COMPILER=/path/to/mpicc`` and ``-D MPI_CXX_COMPILER=/path/to/mpicxx``.
Keep the Kokkos compiler wrapper selected by the CUDA preset.

The following example builds LAMMPS for an NVIDIA RTX 4090. Replace
``Kokkos_ARCH_ADA89`` with the architecture of the deployment GPU, such as
``Kokkos_ARCH_AMPERE80`` for A100/A800 or ``Kokkos_ARCH_HOPPER90`` for
H100/H200/H20. The complete architecture list is maintained in the
`LAMMPS Kokkos build documentation
<https://docs.lammps.org/Build_extras.html#kokkos>`__.

.. code-block:: bash

   git clone https://github.com/lammps/lammps.git
   cd lammps

   cmake -S cmake -B build-tace -C cmake/presets/kokkos-cuda.cmake \
     -D CMAKE_BUILD_TYPE=Release \
     -D CMAKE_INSTALL_PREFIX="$PWD/install-tace" \
     -D CMAKE_C_COMPILER=gcc \
     -D Python_EXECUTABLE="$(which python)" \
     -D BUILD_MPI=ON \
     -D BUILD_SHARED_LIBS=ON \
     -D PKG_ML-IAP=ON \
     -D PKG_ML-SNAP=ON \
     -D PKG_PYTHON=ON \
     -D MLIAP_ENABLE_PYTHON=ON \
     -D Kokkos_ARCH_ADA89=ON

   cmake --build build-tace --parallel 8
   cmake --install build-tace
   cmake --build build-tace --target install-python

   export PATH="$PWD/install-tace/bin:$PATH"
   export LD_LIBRARY_PATH="$PWD/install-tace/lib:$LD_LIBRARY_PATH"

Check the installed executable and its matching Python module:

.. code-block:: bash

   lmp -h
   python -c "import lammps.mliap, tace"

Look for ``KOKKOS`` and ``ML-IAP`` in the package list. For other build
options, see the `LAMMPS build documentation <https://docs.lammps.org/Build.html>`__
and the `example build script <https://github.com/xvzemin/tace/blob/main/examples/lammps/install.sh>`__.

.. _lammps-check:

Check a single configuration
----------------------------

From the **TACE repository root**, export an ML-IAP loader next to the
`bundled periodic H/C/N cell <https://github.com/xvzemin/tace/tree/main/examples/lammps/md-cof>`__:

.. code-block:: bash

   cd examples/lammps/md-cof
   tace-export-lammps -m TACE-OAM-7M --device cuda -o model-lammps.pt

With ``--backend auto`` and ``TACE_EXECUTION=auto``, the default operator
backend is EQX.
On CUDA, matching FP32 models such as TACE-OAM-7M, TACE-OAM-L and
TECE-OAM-RRA-1.0 use ``optimized-throughput`` for **one MPI rank**.
Other models use :ref:`AOTInductor <install-aoti>` (``aoti``).
With ``--backend auto``, ``TACE_EXECUTION=eager`` selects ``mliap``,
``compile`` selects ``aoti``, and ``fused`` requires ``optimized-throughput``.
An explicit backend overrides this selection. The export log shows the result.
Pass the loader (``.pt``) to LAMMPS, not the compiled graph (``.pt2``).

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

Choose a backend
----------------

Export on a machine with a software stack and GPU architecture compatible
with the deployment nodes. For the general compiled loader, including MPI:

.. code-block:: bash

   tace-export-lammps -m TACE-OAM-7M --backend aoti --device cuda \
     --aoti-package model-aoti.pt2 -o model-aoti-lammps.pt

Change the filename in ``pair_style`` to ``model-aoti-lammps.pt`` and repeat
the same check. The loader embeds the compiled graph. Use ``--backend mliap``
for eager execution without AOTInductor, or ``--backend optimized`` for
capacity-oriented single-rank execution on supported models.

.. _lammps-multiple-gpus:

Multiple GPUs
-------------

An MPI rank is one process in the simulation. The ``optimized`` and
``optimized-throughput`` loaders require exactly one rank and use one GPU.
Making more GPUs visible does not distribute the model.

To split a simulation across GPUs, export the same weights with
``--backend aoti`` or ``--backend mliap`` and point ``pair_style`` to the new
loader. Use a CUDA-aware MPI build and one rank per GPU. For two GPUs
on one node:

.. code-block:: bash

   mpirun -np 2 lmp -k on g 2 -sf kk -pk kokkos newton on neigh half -in in.check

For multiple nodes, use the scheduler's MPI launcher, make the loader and its
dependencies available to each rank, and set the GPU count per node according
to the `Kokkos launch guide <https://docs.lammps.org/Speed_kokkos.html>`__.
For supported regional distributed models, ``--backend regional-mpi``
exports a dedicated ML-IAP loader. See :ref:`execution-plans`.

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
