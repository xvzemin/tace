NVIDIA ALCHEMI Toolkit
======================

:ref:`Install NVIDIA ALCHEMI Toolkit <nvalchemi-installation>`.
Build the batch and model on the same CUDA device:

.. code-block:: python

    from ase.build import bulk
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.neighbors import compute_neighbors
    from tace.interface.nvalchemi import TACEWrapper

    model = TACEWrapper.from_checkpoint("TACE-OAM-L", device="cuda")
    batch = Batch.from_data_list([
        AtomicData.from_atoms(bulk("Si", "diamond", a=5.43), device="cuda"),
        AtomicData.from_atoms(bulk("Cu", "fcc", a=3.61), device="cuda"),
    ])
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    results = model(batch)
    print(results["energy"].shape, results["forces"].shape)

Expect two energies ``(2, 1)`` and three force vectors ``(3, 3)``.
``compute_neighbors`` fills the batch in place using the model cutoff.

For :ref:`compiled inference <tace-export-tutorial>`, replace ``"TACE-OAM-L"``
with ``"model.pt2"``. Include forces and any required stress when exporting.
