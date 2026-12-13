Choose an execution plan
========================

Use ``tace-train`` for training, fine-tuning and resuming a checkpoint.
TACE matches the requested outputs, live layers, precision and device. A
matching CUDA model can run as one program. Otherwise TACE can fuse
individual blocks and leave the remaining operations unchanged.

Train and validate
------------------

Place the 3BPA data in ``~/dataset/3BPA`` as specified in
`o3.yaml <https://github.com/xvzemin/tace/blob/main/examples/train/benchmark/3BPA/o3.yaml>`_.
From the checkout root, run:

.. code-block:: bash

   cd examples/train/benchmark/3BPA
   tace-train -cn o3.yaml misc.log_level=debug

Check ``Training backend`` for the device, strategy and EQX backend.
For this TF32 energy and force model, ``Training execution: compile``
indicates that TACE compiles the predictions, loss and parameter gradients
together on supported CUDA systems. Set ``TACE_USE_COMPILE=0`` to keep EQX
without compilation. A regional plan may keep the existing operators
when no further fusion applies.
Fine-tuning keeps the configured adapters and optimizer groups.

For matching FP32 energy, force and stress models, ``trainer.strategy: auto``
selects ``SimpleDDPStrategy`` for joint loss and gradient computation.
An explicit strategy is preserved. For eligible single-GPU runs the planner times direct
execution and replay on real training steps, including backward. It does not
run extra optimizer updates. Validation uses a separate forward pass.
Exclude compilation and initial graph capture from steady-state timing.
For a baseline, run ``TACE_USE_OPTIMIZE=0 tace-train -cn o3.yaml`` in
a separate directory with the same data and compare validation metrics.

Inspect a Python model
----------------------

Set the device, properties and mode before choosing a plan. Use the returned
model for subsequent calls.

.. code-block:: python

   import torch
   from tace import optimize
   from tace.lightning import load_tace

   device = "cuda" if torch.cuda.is_available() else "cpu"
   model = load_tace("TACE-OAM-L", device=device, matmul="ieee")
   model = optimize(model.eval().requires_grad_(False))
   print(model.execution_plan)

Frozen models can reuse projections of the weights. Rebuild the plan from
the original model after changing weights or precision. On CPU the call
returns the original model. Set ``TACE_USE_OPTIMIZE=0`` to disable automatic
planning without changing the :doc:`operator backend <environment_variables>`.

Run a simulation
----------------

:doc:`ASE <ase>` and :doc:`TorchSim <torchSim>` plan supported CUDA models
automatically. Pass ``optimize=False`` to either calculator for a baseline.
For repeated small structures, TACE compares direct evaluation and CUDA
Graph replay on the current device. Changing the neighbors does not require
reusing the previous edge list.

For a portable TACE checkpoint, keep the training output. For a CUDA
inference package, see :ref:`tace-export-tutorial`. To request a supported
FP32 whole-model package explicitly, use one of the following:

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --device cuda --backend optimized -o potential.pt2
   tace-export-lammps -m TACE-OAM-L --backend optimized-throughput -o potential.pt

Check energies, forces and stress against the original model on the same
structure. The second command exports a single-rank ML-IAP loader. For
multiple ranks see :doc:`lammps`.

Python API
----------

.. autofunction:: tace.optimize
