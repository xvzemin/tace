LAMMPS ML-IAP
=============

.. _build-lammps:

Build LAMMPS
------------

Install the :ref:`Python dependencies <install-mliap>` and activate your TACE
environment. For multiple GPUs, select CUDA-aware MPI **before** running CMake.
Replace ``Kokkos_ARCH_ADA89`` (RTX 4090) with the
`Kokkos architecture <https://docs.lammps.org/Build_extras.html#kokkos>`__
of your GPU.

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

Check that ``lmp -h`` lists ``KOKKOS`` and ``ML-IAP``.
See :download:`examples/lammps/install.sh <../../../../examples/lammps/install.sh>` for the build script.

.. _lammps-check:

Check one configuration
-----------------------

From the TACE repository root, export a loader for the H/C/N structure in
:download:`examples/lammps/md-cof/in-mzl.lammps-data <../../../../examples/lammps/md-cof/in-mzl.lammps-data>`:

.. code-block:: bash

   cd examples/lammps/md-cof
   tace-export-lammps -m TACE-OAM-L --device cuda -o model-lammps.pt

Use the ``.pt`` loader in LAMMPS, not a ``.pt2`` graph.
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

``run 0`` evaluates the 288-atom cell without advancing it. Expect
``PotEng`` ≈ −1984.86 eV and ``Fmax`` ≈ 0.48404 eV/Å.
:download:`examples/lammps/md-cof/in.lmp <../../../../examples/lammps/md-cof/in.lmp>`
runs **two million MD steps**. Adjust it before use.

.. _lammps-multiple-gpus:

Multiple GPUs
-------------

Reuse the loader with CUDA-aware MPI and one rank per GPU.
For two GPUs on one node:

.. code-block:: bash

   mpirun -np 2 lmp -k on g 2 -sf kk -pk kokkos newton on neigh half gpu/aware on -in in.check

On multiple nodes, use the scheduler's launcher and set the GPU count
**per node**. Each rank needs the same loader and dependencies. See the
`Kokkos launch guide <https://docs.lammps.org/Speed_kokkos.html>`__.

.. dropdown:: Choose an export backend

   By default, supported CUDA models use ``optimized-throughput`` and other
   models use :ref:`AOTInductor <install-aoti>`. The export log shows the
   selected backend. Model precision is fixed at export.

   Export on a machine with a software stack and GPU architecture compatible
   with the deployment nodes. For the general compiled loader, including MPI:

   .. code-block:: bash

      tace-export-lammps -m TACE-OAM-L --backend aoti --device cuda \
        --aoti-package model-aoti.pt2 -o model-aoti-lammps.pt

   Change the filename in ``pair_style`` to ``model-aoti-lammps.pt`` and repeat
   the same check. The loader embeds the compiled graph. Use ``--backend mliap``
   for eager execution without AOTInductor, or ``--backend optimized`` for
   capacity-oriented execution on supported models.

.. dropdown:: Check MPI exchange with only one GPU

   Two ranks can share one visible GPU for a correctness check with the eager
   ML-IAP loader. ``-np 2`` sets the rank count; ``g 1`` sets the number of
   visible GPUs on the node. Compare the step-0 energy and force with the
   single-rank result above. This is not a two-GPU speed test.

   .. code-block:: bash

      CUDA_VISIBLE_DEVICES=0 mpirun -np 2 lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.check
