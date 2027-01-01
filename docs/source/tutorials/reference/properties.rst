Data formats, labels and units
==============================

TACE reads structures via `ASE I/O <https://docs.ase-lib.org/ase/io/io.html>`__,
`ASE databases <https://docs.ase-lib.org/ase/db/db.html>`__ and ASE-LMDB.
A source database is not a TACE graph cache; use :doc:`/tutorials/configuration/dataset`
for graph storage and :ref:`training-data` for label-key mapping.

Common labels for one structure
-------------------------------

.. list-table::
   :header-rows: 1

   * - Label
     - Units
     - Shape for :math:`N` atoms
   * - ``energy``
     - eV
     - scalar, total for the structure
   * - ``forces``
     - eV/Å
     - ``(N, 3)``
   * - ``stress``
     - eV/Å³ (ASE sign, positive in tension)
     - ``(3, 3)``, flattened nine components, or ASE Voigt ``(6,)``
   * - ``total_charge``
     - elementary charge
     - scalar per structure
   * - ``total_spin``
     - spin multiplicity, no conversion
     - scalar per structure (0 if missing, 1 for a singlet)
   * - ``initial_noncollinear_magmoms``
     - μB
     - ``(N, 3)``
   * - ``noncollinear_magnetic_forces``
     - eV/μB
     - ``(N, 3)``
   * - ``hessian``, ``direct_hessian``
     - eV/Å²
     - ``(3N, 3N)``, row-major flattened matrix, ``(N, N, 3, 3)`` or ``(N², 3, 3)``

Stress Voigt order is ``xx, yy, zz, yz, xz, xy``. Hessian output contains all
ordered pairs (including self pairs) as ``(N², 3, 3)``. Edge quantities
instead follow the neighbor list and need not contain every pair. The
`property registry <https://github.com/xvzemin/tace/blob/main/tace/dataset/quantity.py>`__
lists all supported labels. See :doc:`/tutorials/extensions/hip_tace` for the distinction
between the direct prediction and an energy Hessian.
