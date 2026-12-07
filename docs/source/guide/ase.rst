ASE calculations
================

Use an `ASE <https://docs.ase-lib.org/>`__ calculator with a registered
model name, an eager model or a compiled package. For a first prediction see
:doc:`/start/predict`.

.. code-block:: python

   from ase.build import bulk
   from tace.interface.ase import TACEAseCalc

   atoms = bulk("Cu")
   atoms.calc = TACEAseCalc("TACE-OAM-L", device="cpu", dtype="float32")
   energy, forces, stress = (
       atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
   )

For this periodic cell ASE returns a total energy in eV, one force vector in
eV/Å per atom, and six stress components in eV/Å³. For a multi-fidelity
model, pass ``fidelity_idx`` to select the fitted head; the index must match
the training data. Use the `ASE examples <https://github.com/xvzemin/tace/tree/main/examples/ase>`__
for molecular vibrations and transition-state searches.

.. dropdown:: Relax the atoms in a fixed cell

   Starting from the calculator above, displace one atom in a conventional
   Cu cell so the optimizer has a nonzero force to follow:

   .. code-block:: python

      from ase.optimize import BFGS

      copper = bulk("Cu", cubic=True)
      copper.positions[0, 0] += 0.05
      copper.calc = atoms.calc
      converged = BFGS(copper, logfile=None).run(fmax=0.02, steps=30)
      print(converged)  # True when the largest atomic force is below 0.02 eV/Å

.. _ase-neighbor-lists:

Neighbor lists
--------------

Set ``neighborlist_backend`` to select a :doc:`neighbor_list` implementation
(default: ``"matscipy"``). For repeated calls in MD, ``neighbor_skin=0.5``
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

.. autoclass:: tace.interface.ase.TACEAseCalc
   :no-members:

.. autoclass:: tace.interface.ase.GeneralTACEAseCalc
   :no-members:
