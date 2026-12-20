TorchSim calculator
===================

Use `TorchSim <https://torchsim.github.io/torch-sim/>`__ for batched atomistic simulations.

.. code-block:: bash

    pip install "tace[torchsim]"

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

The calculator uses eager EQX operators by default. For repeated CUDA
calculations, pass ``optimize=True`` to select a supported :ref:`execution plan
<execution-plans>` or ``enable_compile=True`` to compile predictions.

.. _torchsim-neighbor-lists:

Neighbor lists
--------------

``neighbor_list_fn`` defaults to ``torch_sim.neighbors.torchsim_nl``.
A custom callable takes ``(positions, cell, pbc, cutoff, system_idx)``
and returns ``(edge_index, system_mapping, unit_shifts)``.
For repeated MD steps, set ``neighbor_skin=0.5`` (angstroms) on the
calculator to reuse candidate pairs between searches. Each system uses its
own cell, and the model receives only edges inside its original cutoff.
With TorchSim 0.7 or newer, ``pbc`` has shape ``(n_systems, 3)``. Periodic
and nonperiodic structures can share a batch.
Use an uncapped neighbor search with this option. Leave it at zero for
independent structures or custom lists that do not use a distance cutoff.
See :doc:`neighbor_list` and the
`TorchSim examples <https://github.com/xvzemin/tace/tree/main/examples/torchSim>`_.

.. autoclass:: tace.interface.torchsim.TACETorchSimCalc
   :no-members:
