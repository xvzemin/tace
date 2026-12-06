Predict energy and forces
=========================

.. rst-class:: tace-trail

   Silicon · released TACE-OAM-7M weights · CPU

With :doc:`TACE installed </install/install>`, make a two-atom diamond cell
and attach the calculator:

.. code-block:: python

   from ase.build import bulk
   from tace.interface.ase import TACEAseCalc

   atoms = bulk("Si", "diamond", a=5.43)
   atoms.calc = TACEAseCalc("TACE-OAM-7M", device="cpu", dtype="float32")
   print(atoms.get_potential_energy())  # eV for the cell
   print(atoms.get_forces().shape)      # (2, 3)

The first call downloads the weights if they are not cached. Expect about
**−10.82 eV for the two atoms together**. The forces are near zero in this
symmetric structure. To see a nonzero force, displace one atom in the same cell:

.. code-block:: python

   atoms.positions[0, 0] += 0.05       # Å
   print(atoms.get_forces()[0, 0])     # about -0.66 eV/Å

To use :doc:`your own checkpoint <train>`, replace the model name with its
file path. See :doc:`/guide/foundation` for other released weights or
:doc:`/guide/ase` for relaxation and dynamics.
