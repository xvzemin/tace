Data formats, labels and units
==============================

TACE reads structures via `ASE I/O <https://docs.ase-lib.org/ase/io/io.html>`__,
`ASE databases <https://docs.ase-lib.org/ase/db/db.html>`__ and ASE-LMDB.
A source database is not a TACE graph cache; use :doc:`/tutorials/configuration/dataset`
for graph storage and :ref:`training-data` for label-key mapping.

Shapes are for one structure with :math:`N` atoms. A model's architecture
and trained readouts determine which
`registered properties <https://github.com/xvzemin/tace/blob/main/tace/dataset/quantity.py>`__
it can predict.

.. _common-labels-for-one-structure:

Input only
----------

.. list-table::
   :header-rows: 1

   * - Property
     - Shape
     - Units
     - Meaning
   * - ``total_charge``
     - scalar
     - e
     - Net charge; defaults to 0
   * - ``total_spin``
     - scalar
     - Dimensionless
     - Spin multiplicity :math:`2S + 1`; 0 if missing, 1 for a singlet
   * - ``initial_collinear_magmoms``
     - ``(N,)``
     - μB
     - Signed atomic moments
   * - ``initial_noncollinear_magmoms``
     - ``(N, 3)``
     - μB
     - Atomic moment vectors

The default reader also accepts ``charge`` and ``spin`` as structure-level fields.

The :doc:`mTACE examples <../extensions/mtace>` use vector inputs even for
collinear data: supply :math:`(0, 0, m_i)` with the signed moment.

Output only
-----------

.. list-table::
   :header-rows: 1

   * - Property
     - Shape
     - Units
     - Meaning
   * - ``energy``
     - scalar
     - eV
     - Total energy
   * - ``forces``
     - ``(N, 3)``
     - eV/Å
     - Negative energy gradient
   * - ``direct_forces``
     - ``(N, 3)``
     - eV/Å
     - Forces from a direct readout
   * - ``stress``
     - ``(3, 3)``
     - eV/Å³
     - Stress from the energy derivative with respect to strain
   * - ``direct_stress``
     - ``(3, 3)``
     - eV/Å³
     - Stress from the predicted virial tensor
   * - ``virials``
     - ``(3, 3)``
     - eV
     - Negative energy derivative with respect to strain
   * - ``direct_virials``
     - ``(3, 3)``
     - eV
     - Virial tensor from a direct readout
   * - ``hessian``
     - ``(N², 3, 3)``
     - eV/Å²
     - Second derivatives of energy with respect to positions
   * - ``direct_hessian``
     - ``(N², 3, 3)``
     - eV/Å²
     - Atom-pair blocks predicted by :doc:`HIP-TACE <../extensions/hip_tace>`
   * - ``direct_dipole``
     - ``(3,)``
     - Debye
     - Dipole from input charges and a learned correction
   * - ``direct_polarizability``
     - ``(3, 3)``
     - Label units
     - Polarizability from a direct readout
   * - ``conservative_dipole``
     - ``(3,)``
     - e·Å
     - Negative energy derivative with respect to the electric field
   * - ``polarization``
     - ``(3,)``
     - e·Å
     - Cell dipole before division by cell volume
   * - ``conservative_polarizability``
     - ``(3, 3)``
     - e·Å²/V
     - Dipole derivative with respect to the electric field
   * - ``born_effective_charges``
     - ``(N, 3, 3)``
     - e
     - Cell dipole derivatives with respect to atomic positions
   * - ``noncollinear_magnetic_forces``
     - ``(N, 3)``
     - eV/μB
     - Negative energy gradient with respect to the moment vectors
   * - ``collinear_magnetic_forces``
     - ``(N,)``
     - eV/μB
     - Requires an energy model that uses signed scalar moments
   * - ``abs_final_collinear_magmoms``
     - ``(N,)``
     - μB
     - Predicted magnitudes of the final collinear moments
   * - ``final_collinear_magmoms``
     - ``(N,)``
     - μB
     - Signed atomic moments (registered only)
   * - ``total_collinear_magmom``
     - scalar
     - μB
     - Total signed moment (registered only)
   * - ``final_noncollinear_magmoms``
     - ``(N, 3)``
     - μB
     - Atomic moment vectors (registered only)
   * - ``total_noncollinear_magmom``
     - ``(3,)``
     - μB
     - Total moment vector (registered only)

Fields marked *registered only* have no built-in prediction readout.

* Stress labels require a nonzero cell volume and at least one periodic
  direction. Positive stress means tension. Stress and virial labels
  also accept ``(9,)`` or Voigt ``(6,)`` in ``xx, yy, zz, yz, xz, xy`` order.
* Store Hessian labels in ``atoms.info`` for ASE files. Both Hessians
  include all ordered atom pairs, including self pairs.
  Block ``i * N + j`` corresponds to atoms ``i`` and ``j``. Labels may also use
  ``(N, N, 3, 3)``, a ``(3N, 3N)`` matrix or its row-major flattening.
* Electric field derivatives require a model whose energy depends on
  ``electric_field``. The units assume a field in V/Å.

Input and output
----------------

.. list-table::
   :header-rows: 1

   * - Property
     - Shape
     - Units
     - Meaning
   * - ``charges``
     - ``(N,)``
     - e
     - Atomic charges supplied to ``direct_dipole`` or predicted by a charge readout
