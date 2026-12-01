Predict energy and forces
=========================

With :doc:`TACE installed </install/install>`, run:

.. code-block:: python

   from ase.build import bulk
   from tace.interface.ase import TACEAseCalc

   atoms = bulk("Si", "diamond", a=5.43)
   atoms.calc = TACEAseCalc("TACE-OAM-7M", device="cpu", dtype="float32")
   print(atoms.get_potential_energy())  # eV for the cell
   print(atoms.get_forces().shape)      # (2, 3)

The first call downloads the model if it is not cached. For your own trained
weights, replace the model name with the path to the file.
See :doc:`/guide/foundation` for available models or :doc:`/guide/ase` to use
the calculator in a simulation.
