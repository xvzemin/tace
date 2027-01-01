ASE calculator
==============

Predict the total energy, forces and stress of a two-atom silicon cell
using `ASE <https://docs.ase-lib.org/>`__ and the released TACE-OAM-L model.

.. code-block:: python

   from ase.build import bulk
   from tace.interface.ase import TACEAseCalc

   atoms = bulk("Si", "diamond", a=5.43)
   atoms.calc = TACEAseCalc("TACE-OAM-L", device="cpu", dtype="float32")
   print(atoms.get_potential_energy())  # eV for the cell
   print(atoms.get_forces().shape)      # (2, 3)
   print(atoms.get_stress().shape)      # (6,)

Expect about **−10.85 eV** for the cell and forces near zero. Displace
one atom to check the sign and magnitude of the restoring force:

.. code-block:: python

   atoms.positions[0, 0] += 0.05       # Å
   print(atoms.get_forces()[0, 0])     # about -0.64 eV/Å

Use a :doc:`registered name <../foundation>`, :ref:`trained weights <first-calculator>`
or a :ref:`compiled package <tace-export-tutorial>`. For multiple heads,
pass ``fidelity_idx``.

.. dropdown:: Transition state and vibration examples

   Run these scripts in order from ``examples/ase/``, starting with
   :download:`examples/data/TS2-AA-on-phase-O5.vasp <../../../../examples/data/TS2-AA-on-phase-O5.vasp>`:

   #. :download:`examples/ase/transient_state_relax.py <../../../../examples/ase/transient_state_relax.py>`
   #. :download:`examples/ase/Intrinsic_reaction_coordinate.py <../../../../examples/ase/Intrinsic_reaction_coordinate.py>`
   #. :download:`examples/ase/nudged_elastic_band.py <../../../../examples/ase/nudged_elastic_band.py>`
   #. :download:`examples/ase/vibration_analysis.py <../../../../examples/ase/vibration_analysis.py>`

.. dropdown:: Relax the atoms in a fixed cell

   Relax the displaced silicon structure using the same calculator:

   .. code-block:: python

      from ase.optimize import BFGS

      converged = BFGS(atoms, logfile=None).run(fmax=0.02, steps=30)
      print(converged)  # True when the largest atomic force is below 0.02 eV/Å

.. dropdown:: Evaluate or relax independent structures

   Use one calculator for several structures. Each FIRE optimization has
   its own velocities and time step. When one finishes, the next structure
   takes its place. The returned copies follow the input order.

   .. code-block:: python

      from tace.interface.ase import relax_batch

      cells = [bulk("Si", "diamond", a=a) for a in (5.35, 5.43, 5.50)]
      calc = atoms.calc
      initial = calc.calculate_batch(cells)
      final = relax_batch(calc, cells, batch_size=2, steps=30, fmax=0.02)
      print(initial[0]["energy"], final[0].get_forces().shape)  # eV, (2, 3)

   To optimize the cell as well, set ``relax_cell=True``. This requires
   three-dimensional periodicity and a model that returns stress.

.. _ase-neighbor-lists:

Neighbor lists
--------------

For MD, set ``neighbor_skin=0.5`` to reuse candidate pairs within a 0.5 Å
skin. The model cutoff stays unchanged. By default, ASE uses
``neighborlist_backend="alchemiops"`` and no skin.
See :doc:`../reference/neighbor_list`.

.. dropdown:: Read extra model inputs

   ``GeneralTACEAseCalc.keys`` maps each model input to a key in
   ``Atoms.info`` (per system) or ``Atoms.arrays`` (per atom):

   .. code-block:: python

       from ase.io import read
       from tace.interface.ase import GeneralTACEAseCalc

       atoms = read("magnetic_structure.xyz")
       atoms.calc = GeneralTACEAseCalc(
           "mtace.pt", keys={"initial_noncollinear_magmoms": "spin"}
       )

.. dropdown:: Add a D3 correction

   Only :ref:`add DFT-D3 <install-d3>` if your model's targets do not already
   include this correction.

   .. code-block:: python

      from tace.interface.ase import TACEAseCalc, add_dispersion

      atoms.calc = add_dispersion(TACEAseCalc("TACE-OAM-L", device="cpu"),
                                  dispersion_xc="pbe")

.. dropdown:: Calculator API

   .. autoclass:: tace.interface.ase.TACEAseCalc
      :no-members:

   .. autoclass:: tace.interface.ase.GeneralTACEAseCalc
      :no-members:
