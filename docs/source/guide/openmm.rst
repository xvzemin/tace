OpenMM
======

Use a TACE ASE calculator as the potential in
`OpenMM-ML <https://github.com/openmm/openmm-ml>`__. With its
:doc:`optional dependency installed </install/install>`, run the bundled
toluene example from the checkout root:

.. code-block:: bash

   python examples/openmm/openmm_ase.py examples/data/toluene/toluene.pdb --model TACE-OAM-L

The script passes the PDB topology and calculator to
``MLPotential("ase").createSystem``, sets the atomic positions, and prints
the potential energy **without advancing a step**. For the bundled toluene
structure, expect about −8,919 kJ/mol. To check the result independently,
evaluate the **same PDB coordinates** in ASE and convert eV per structure
to OpenMM's kJ/mol:

.. code-block:: python

   from ase.io import read
   from openmm import unit
   from tace.interface.ase import TACEAseCalc

   atoms = read("examples/data/toluene/toluene.pdb")
   atoms.calc = TACEAseCalc("TACE-OAM-L", device="cpu")
   energy = atoms.get_potential_energy() * unit.ev
   print((energy * unit.AVOGADRO_CONSTANT_NA).value_in_unit(unit.kilojoules_per_mole))

For an ML/MM partition rather than a fully learned system,
OpenMM-ML provides ``createMixedSystem`` with the indices of the ML atoms.
See the `OpenMM-ML guide <https://github.com/openmm/openmm-ml#usage>`__
and :ref:`ase-neighbor-lists` for TACE's neighbor settings.
