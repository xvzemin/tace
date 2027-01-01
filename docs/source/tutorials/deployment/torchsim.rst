TorchSim calculator
===================

:ref:`Install TorchSim <install-torchsim>` to evaluate multiple structures
in one batch. This example combines silicon and copper.

.. code-block:: python

    from ase.build import bulk
    from torch_sim.io import atoms_to_state
    from tace.interface.torchsim import TACETorchSimCalc

    calc = TACETorchSimCalc("TACE-OAM-L", device="cpu", dtype="float32")
    state = atoms_to_state([bulk("Si"), bulk("Cu")], device=calc.device, dtype=calc.dtype)
    results = calc(state)
    energy, forces, stress = results["energy"], results["forces"], results["stress"]
    print(energy.shape, forces.shape, stress.shape)

Expect two total energies, three force vectors (two Si atoms and one Cu),
and two stress tensors: ``(2,)``, ``(3, 3)``, ``(2, 3, 3)``. Use
``device="cuda"`` for GPU batches. Set ``compute_stress=False`` when only
energy and forces are needed.

For a multi-fidelity model, set ``fidelity_idx`` on the calculator or pass
an integer tensor of shape ``(n_systems,)`` in ``state.system_extras["fidelity_idx"]``.

.. _torchsim-neighbor-lists:

Neighbor lists
--------------

``neighbor_list_fn`` defaults to ``torch_sim.neighbors.torchsim_nl``.
A custom callable takes ``(positions, cell, pbc, cutoff, system_idx)``
and returns ``(edge_index, system_mapping, unit_shifts)``.
For repeated MD steps, set ``neighbor_skin=0.5`` (angstroms) on the
calculator to reuse candidate pairs between searches. Each system uses its
own cell, and the model receives only edges inside its original cutoff.
``pbc`` has shape ``(n_systems, 3)``, so periodic and nonperiodic structures
can share a batch.
Use an uncapped neighbor search with this option. Leave it at zero for
independent structures or custom lists that do not use a distance cutoff.
See :doc:`/tutorials/reference/neighbor_list`.

.. dropdown:: Batch examples

   Run these scripts from ``examples/torchSim/`` with
   :download:`examples/data/liquid-64.xyz <../../../../examples/data/liquid-64.xyz>`:

   * :download:`examples/torchSim/batchStatic.py <../../../../examples/torchSim/batchStatic.py>`
   * :download:`examples/torchSim/batchOPT.py <../../../../examples/torchSim/batchOPT.py>`
   * :download:`examples/torchSim/batchMD.py <../../../../examples/torchSim/batchMD.py>`

.. dropdown:: Calculator API

   .. autoclass:: tace.interface.torchsim.TACETorchSimCalc
      :no-members:
