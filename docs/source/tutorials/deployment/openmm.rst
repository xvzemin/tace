OpenMM
======

Use a TACE ASE calculator as the potential in
`OpenMM-ML <https://github.com/openmm/openmm-ml>`__. With its
:ref:`optional dependency installed <install-openmm>`, run
:download:`examples/openmm/openmm_ase.py <../../../../examples/openmm/openmm_ase.py>`
with :download:`examples/data/toluene/toluene.pdb <../../../../examples/data/toluene/toluene.pdb>`
from the repository root:

.. code-block:: bash

   python examples/openmm/openmm_ase.py examples/data/toluene/toluene.pdb --model TACE-OAM-L

The script computes the energy without advancing the simulation.
Expect about **−8,919 kJ/mol**.

.. dropdown:: Check the energy against ASE

   Use the same PDB coordinates and convert eV per structure to kJ/mol:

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
