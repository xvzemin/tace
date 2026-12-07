Build LAMMPS for TACE
=====================

Use the `LAMMPS build documentation <https://docs.lammps.org/Build.html>`__ or
the `example build script <https://github.com/xvzemin/tace/blob/main/examples/lammps/install.sh>`__.
Choose the architecture of the target GPU and match the Python and CUDA
installations used by TACE. For deployment, return to :doc:`/guide/lammps`.

Requirements
------------

* Build LAMMPS with ``KOKKOS``, ``ML-IAP``, ``ML-SNAP``, and ``PYTHON``.
  ``ML-SNAP`` is a build dependency of ``ML-IAP`` even though TACE does not
  use a SNAP descriptor.
* LAMMPS and TACE must use the same Python environment. That environment must
  contain TACE, PyTorch, Cython, and the CuPy package matching the CUDA major
  version.
* TACE ML-IAP currently requires the CUDA Kokkos backend.
* One MPI rank on one GPU does not require CUDA-aware MPI. Any run with more
  than one rank requires a CUDA-aware MPI implementation.
* AOTI export requires ``torch>=2.13``. AOTI packages are specific to
  their deployment software stack and accelerator target, so export on a
  machine compatible with the deployment nodes.

Build LAMMPS
------------

The following example builds LAMMPS for an NVIDIA RTX 4090. Replace
``Kokkos_ARCH_ADA89`` with the architecture of the deployment GPU, such as
``Kokkos_ARCH_AMPERE80`` for A100/A800 or ``Kokkos_ARCH_HOPPER90`` for
H100/H200/H20. The complete architecture list is maintained in the
`LAMMPS Kokkos build documentation
<https://docs.lammps.org/Build_extras.html#kokkos>`__.

.. code-block:: bash

   pip install "tace[lammps12]"  # use lammps13 for CUDA 13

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

For multi-rank GPU runs, put the CUDA-aware MPI installation on your path
**before** configuring. If CMake finds a different MPI installation, specify
its wrappers in the configure command with ``-D MPI_C_COMPILER=/path/to/mpicc``
and ``-D MPI_CXX_COMPILER=/path/to/mpicxx``. The CUDA preset selects Kokkos'
compiler wrapper; do not replace it with a plain C++ compiler.

Check the installed executable and its matching Python module:

.. code-block:: bash

   lmp -h
   python -c "import lammps.mliap, tace"

Look for ``KOKKOS`` and ``ML-IAP`` in the package list. Then run the
:doc:`single-configuration force check </guide/lammps>` on the target GPU.
