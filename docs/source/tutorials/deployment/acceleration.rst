.. _acceleration-tutorial:
.. _execution-plans:

Acceleration
============

.. tip::

   Choose the inference engine that best fits your workflow.

.. only:: html

   .. container:: tace-route-map

      .. image:: /_static/inference.svg
         :class: inference dark-light
         :alt: Inference. ASE is the first choice for non-batched workflows.
               TorchSim automatically sizes batches with one worker per GPU.
               LAMMPS splits one MD simulation across GPUs. NVIDIA ALCHEMI
               Toolkit supports multi-GPU batch and long-range
               electrostatics. OpenMM supports full ML and hybrid ML/MM
               simulations via OpenMM-ML.

.. only:: not html

   **Inference**

   * **ASE:** First choice for non-batched workflows.
   * **TorchSim:** Automatic batch sizing with one worker per GPU.
   * **LAMMPS:** Multi-GPU MD with MPI.
   * **NVIDIA ALCHEMI Toolkit:** Multi-GPU batch and long-range electrostatics.
   * **OpenMM:** Full ML or hybrid ML/MM simulations via OpenMM-ML.

.. tip::

   Start with the defaults. EquivariantX (EQX) accelerates individual
   operations. ``TACE_EXECUTION=auto`` chooses how to run the model.

.. container:: tace-choices

   CUDA

   Training
      Use a fused model, compile the graph or fuse individual blocks.

   Validation
      Predict separately, including requested derivatives.

   Inference
      Use a fused model when available, otherwise run eagerly.

   :doc:`LAMMPS <lammps>`
      Export an optimized or AOTInductor-backed ML-IAP loader.

TACE selects a plan from the architecture and requested outputs.
TACE-7M, TACE-L and TECE-RRA have dedicated CUDA implementations.
CPU calculations use PyTorch.

Check a training run
--------------------

Use :download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`
and run ``tace-train -cn tace.yaml`` as in :ref:`first-fit`.
Check the log after the first validation. For example:

.. code-block:: text

   [INFO] Training execution: compile (joint loss and gradients)
   [INFO] Validation execution: compile (prediction graph)

Training computes the loss and parameter gradients. Validation can still
differentiate energy to get forces, but does not update weights.
Compare timings after compilation and warm-up, using the same batch and
precision. For a baseline, set ``TACE_EXECUTION: "eager"`` in ``misc.env``.
This keeps EQX enabled. See :doc:`../reference/environment_variables` for
other modes and operator switches.

.. dropdown:: Which training jobs can use a fused loss?

   The joint CGTP path supports ``mae_per_atom_energy`` with
   ``l2mae_forces`` or ``l2mae_free_forces`` and optional ``mae_voigt_stress``.
   With ``trainer.strategy: auto``, eligible jobs use ``SimpleDDPStrategy``.
   Other models may fuse individual blocks. See :ref:`config-loss` for
   masking and Hessian training.

.. dropdown:: Export a training graph for a fixed batch size

   Pass a training-mode model, its loss and a labelled batch on the same CUDA device:

   .. code-block:: python

      from tace.execution.compile.training import export_training

      export_training(model, loss, batch, "training.pt2", dynamic_shapes=True)

   Use the same model and loss with the execution callback:

   .. code-block:: yaml

      callbacks:
        execution:
          _target_: tace.lightning.execution.ExecutionCallback
          training_package: /absolute/path/to/training.pt2

   Keep the number of structures per batch fixed. The package takes live
   weights and buffers. It does not support conservative Hessian losses.

Run inference
-------------

Use weights directly with :doc:`ASE <ase>`, :doc:`TorchSim <torchsim>`,
:doc:`nvalchemi` or ``tace-eval``. For a Python model, freeze the weights
before selecting a plan:

.. code-block:: python

   from tace import load_tace, optimize

   model = load_tace("TACE-OAM-L", device="cuda")
   model = optimize(model.eval().requires_grad_(False))
   print(model.execution_plan)

Rebuild the plan if you change the weights or precision.

.. _tace-export-tutorial:
.. _install-aoti:

Compile for inference
---------------------

To reuse a compiled model, export it on the target device with
PyTorch ``>=2.13`` and AOTInductor (AOTI):

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --backend aoti --device cuda -o model.pt2

Check the package on silicon and compare with the :doc:`ASE example <ase>`:

.. code-block:: python

   from ase.build import bulk
   from tace.interface.ase import TACEAseCalc

   atoms = bulk("Si", "diamond", a=5.43)
   atoms.calc = TACEAseCalc("model.pt2", device="cuda")
   print(atoms.get_potential_energy(), atoms.get_forces().shape)

Python, ASE, TorchSim and NVIDIA ALCHEMI Toolkit can load the same
``.pt2``. For a dedicated CUDA package use ``--backend optimized``.
LAMMPS needs a :ref:`separate loader <lammps-check>`.

.. important::

   Export all required properties. A compiled package keeps its export
   precision. To change precision, export again from the original weights.

.. _eqx-streaming:

GPU memory
----------

TACE favors speed when the calculation fits. Under memory pressure it can
process independent structures in groups, stream radial projections or
recompute activations. The global training batch and number of updates
stay the same. If memory is still tight, reduce :ref:`the batch size <epoch-sampling>`.
Fixed-shape exports require the original input shapes.

.. dropdown:: Python API

   .. autofunction:: tace.optimize
