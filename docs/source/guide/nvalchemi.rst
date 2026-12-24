NVIDIA ALCHEMI Toolkit
======================

For the `NVIDIA ALCHEMI Toolkit <https://github.com/NVIDIA/nvalchemi-toolkit>`__,
install the optional dependency with ``pip install "tace[nvalchemi]"``.
Build a batch on the same CUDA device as the model:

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

Expect energy shape ``(2, 1)`` and force shape ``(3, 3)``: one energy per
structure and one force vector per atom. The neighbor call fills the batch
in place using the model cutoff and a full COO neighbor list.
For compiled inference, use the same :ref:`AOTI export <tace-export-tutorial>`
as Python, ASE and TorchSim:

.. code-block:: python

    model = TACEWrapper.from_checkpoint("model.pt2", device="cuda")

Include forces and any required stress output at export time. With weights,
the wrapper computes derivatives using autograd. With a package it reads them
from the exported graph. See :ref:`nvalchemi-installation` and :doc:`neighbor_list`.
