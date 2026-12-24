ASE calculator
==============

Predict the total energy, forces and stress of a two-atom silicon cell
using `ASE <https://docs.ase-lib.org/>`__ and the released TACE-OAM-7M model.

.. code-block:: python

   from ase.build import bulk
   from tace.interface.ase import TACEAseCalc

   atoms = bulk("Si", "diamond", a=5.43)
   atoms.calc = TACEAseCalc("TACE-OAM-7M", device="cpu", dtype="float32")
   print(atoms.get_potential_energy())  # eV for the cell
   print(atoms.get_forces().shape)      # (2, 3)
   print(atoms.get_stress().shape)      # (6,)

The first call downloads the weights if they are not cached. Expect about
**−10.82 eV for the two atoms together**. The forces are near zero in this
symmetric structure. To see a nonzero force, displace one atom in the same cell:

.. code-block:: python

   atoms.positions[0, 0] += 0.05       # Å
   print(atoms.get_forces()[0, 0])     # about -0.66 eV/Å

Replace ``"TACE-OAM-7M"`` with a :doc:`registered model name <foundation>`,
your :ref:`trained weights <first-calculator>` or a compatible
:ref:`compiled package <tace-export-tutorial>`.

For this periodic cell ASE returns a total energy in eV, one force vector in
eV/Å per atom, and six stress components in eV/Å³. For a multi-fidelity
model, pass ``fidelity_idx`` to select the fitted head; the index must match
the training data. Use the `ASE examples <https://github.com/xvzemin/tace/tree/main/examples/ase>`__
for molecular vibrations and transition-state searches.

.. dropdown:: Relax the atoms in a fixed cell

   Relax the displaced silicon structure using the same calculator:

   .. code-block:: python

      from ase.optimize import BFGS

      converged = BFGS(atoms, logfile=None).run(fmax=0.02, steps=30)
      print(converged)  # True when the largest atomic force is below 0.02 eV/Å

.. _ase-neighbor-lists:

Neighbor lists
--------------

Set ``neighborlist_backend`` to select a :doc:`neighbor_list` implementation
(default: ``"alchemiops"``). For repeated calls in MD, ``neighbor_skin=0.5``
reuses a candidate list with a 0.5 Å skin. The default ``0.0`` disables reuse.

Additional inputs
-----------------

``GeneralTACEAseCalc.keys`` maps each model input to a key in
``Atoms.info`` (per system) or ``Atoms.arrays`` (per atom):

.. code-block:: python

    from ase.io import read
    from tace.interface.ase import GeneralTACEAseCalc

    atoms = read("magnetic_structure.xyz")
    atoms.calc = GeneralTACEAseCalc(
        "mtace.pt", keys={"initial_noncollinear_magmoms": "spin"}
    )

Only if your model needs an additional D3 correction, install ``tace[d3]``
and wrap the base calculator; do not add a correction already present in
its targets:

.. code-block:: python

   from tace.interface.ase import TACEAseCalc, add_dispersion

   atoms.calc = add_dispersion(TACEAseCalc("TACE-OAM-L", device="cpu"),
                               dispersion_xc="pbe")

Calculator API
--------------

.. autoclass:: tace.interface.ase.TACEAseCalc
   :no-members:

.. autoclass:: tace.interface.ase.GeneralTACEAseCalc
   :no-members:
