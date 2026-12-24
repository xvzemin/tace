.. _acceleration-tutorial:

Acceleration
============

Default execution
-----------------

EQX is enabled by default. It uses native CUDA kernels when available
and PyTorch operators on the selected device otherwise. Using EQX does
not require compiling the model. Leave ``TACE_EXECUTION`` unset or set it to
``auto`` for the following choices.

.. image:: /_static/execution.svg
   :width: 100%
   :alt: CUDA training prefers a matching model plan, then compilation or block fusion. Validation runs a separate prediction pass. Python, ASE, TorchSim and NVIDIA ALCHEMI Toolkit accept weights or a shared .pt2 export. LAMMPS uses its own loader.

Only ``auto`` searches for an alternative plan. With ``fused``, TACE checks the
architecture and task and raises an error if no whole-model CUDA plan matches.
With ``compile``, TACE requests PyTorch compilation even for models that have
a dedicated CUDA implementation. See :doc:`environment_variables` for
per-model overrides.

.. important::

   By default, ``tace-export-lammps`` selects the single-rank loader for
   matching TACE-OAM-7M, TACE-OAM-L and TECE-OAM-RRA-1.0 architectures.
   It runs one MPI process on one GPU. To split one simulation across
   :ref:`multiple GPUs <lammps-multiple-gpus>`, export with ``--backend aoti``
   and run one MPI rank per GPU.

Train with EQX
--------------

Start with ``tace-train -cn tace.yaml``. To compare one model across execution
modes, run each command with the same weights, data and precision:

.. code-block:: bash

   # PyTorch operators, then the same model with EQX
   TACE_EXECUTION=eager TACE_USE_EQX=0 tace-train -cn tace.yaml
   TACE_EXECUTION=eager tace-train -cn tace.yaml

   # Generic compilation or a matching CUDA program
   TACE_EXECUTION=compile tace-train -cn tace.yaml
   TACE_EXECUTION=fused tace-train -cn tace.yaml

Compiling during training still produces a regular checkpoint, not an
:ref:`AOTI package <tace-export-tutorial>`. Exclude initial
compilation when comparing epoch times. For long-range energy, force and
stress training, see the :doc:`LES recipe <les>`.

.. _eqx-streaming:

Memory and backend selection
----------------------------

EQX prioritizes throughput by default. To stream the full radial MLP in
supported convolutions, set ``TACE_MEMORY_FIRST=1``. To use
`OpenEquivariance <https://github.com/PASSIONLab/OpenEquivariance>`__ in place
of EQX, install the :doc:`extra </install/install>` and set
``TACE_USE_EQX=0 TACE_USE_OEQ=1``. See :doc:`environment_variables` for
other backends and precision controls.

.. _execution-plans:

Execution plans
---------------

Use ``tace-train`` for training, fine-tuning and resuming a checkpoint.
TACE matches the requested outputs, live layers, precision and device. A
matching CUDA model can run as one program. Otherwise TACE can fuse
individual blocks and leave the remaining operations unchanged.

Train and validate
~~~~~~~~~~~~~~~~~~

Place the 3BPA data in ``~/dataset/3BPA`` as specified in
`o3.yaml <https://github.com/xvzemin/tace/blob/main/examples/train/benchmark/3BPA/o3.yaml>`_.
From the checkout root, run:

.. code-block:: bash

   cd examples/train/benchmark/3BPA
   tace-train -cn o3.yaml misc.log_level=debug

At INFO level, rank zero reports all eight public settings under ``TACE options``
and ``Operator switches``. ``Architecture`` identifies the model and layers.
``Training backend`` shows the device, strategy, EQX backend and effective
TF32 setting. The TF32 policy does not enable TF32 on CPU.

Training and validation have separate execution paths. For example:

.. code-block:: text

   [INFO] Training execution: compile (joint loss and gradients)
   [INFO] Validation execution: compile (prediction graph)

Training compiles predictions, loss and parameter gradients together.
Validation compiles only the prediction graph, including derivatives needed
for forces or stress. TACE reports validation at the first real validation
pass and whenever its path changes. A ``regional`` plan fuses individual
blocks; if no blocks match, execution stays ``eager``.

For matching FP32 energy, force and stress models, ``trainer.strategy: auto``
selects ``SimpleDDPStrategy`` for joint loss and gradient computation.
An explicit strategy is preserved. The joint CUDA program computes predictions,
loss and parameter gradients. Gradient synchronization and optimizer updates
run outside the program. Validation uses a separate forward pass.

For ``cgtp`` interaction with ``nl_cgtp`` product, set the depth and widths
independently under ``model.config``:

.. code-block:: yaml

   num_layers: 3
   num_channel: 128
   atomic_basis:
     type: cgtp
     num_hidden_channel: 48
   product_basis:
     type: nl_cgtp
     num_hidden_channel: 96

Each ``num_hidden_channel: null`` uses ``num_channel``. The planner selects
convolution and matrix schedules from the layer widths. Large, load-balanced
batches can share a dynamic CUDA program across different graph sizes.
For eligible replay plans the planner times direct execution and CUDA Graph
replay on real training steps, without extra optimizer updates.

Exclude compilation and initial graph capture from steady-state timing.
For a baseline, run ``TACE_EXECUTION=eager tace-train -cn o3.yaml`` in
a separate directory with the same data and compare validation metrics.

For an explicit AOTInductor training package, pass a training-mode model,
its loss and a labelled batch on the same CUDA device:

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
weights and buffers. It is separate from the frozen inference package.

Inspect a Python model
~~~~~~~~~~~~~~~~~~~~~~

Set the device, properties and mode before choosing a plan. Use the returned
model for subsequent calls.

.. code-block:: python

   import torch
   from tace import optimize
   from tace import load_tace

   device = "cuda" if torch.cuda.is_available() else "cpu"
   model = load_tace("TACE-OAM-L", device=device, matmul="ieee")
   model = optimize(model.eval().requires_grad_(False))
   print(model.execution_plan)

Frozen models can reuse projections of the weights. Rebuild the plan from
the original model after changing weights or precision. On CPU the call
returns the original model. Set ``TACE_EXECUTION=eager`` to disable automatic
planning without changing the :doc:`operator backend <environment_variables>`.

.. _tace-export-tutorial:

Compile for inference
---------------------

.. code-block:: bash

   tace-export-eval -m checkpoints_epoch/last.ckpt --backend aoti --device cuda -o model.pt2

The CUDA package is for inference on a compatible target. Check it with a
structure before starting a simulation, for example in ASE:

.. code-block:: python

   from ase.io import read
   from tace.interface.ase import TACEAseCalc

   atoms = read("test.extxyz", index=0)
   atoms.calc = TACEAseCalc("model.pt2", device="cuda")
   print(atoms.get_potential_energy(), atoms.get_forces().shape)

The same ``model.pt2`` works with all four interfaces below. Choose one loader:

.. code-block:: python

   from tace import load_tace
   from tace.interface.ase import TACEAseCalc
   from tace.interface.torchsim import TACETorchSimCalc
   from tace.interface.nvalchemi import TACEWrapper

   model = load_tace("model.pt2", device="cuda")
   ase_calc = TACEAseCalc("model.pt2", device="cuda")
   torchsim_calc = TACETorchSimCalc("model.pt2", device="cuda")
   wrapper = TACEWrapper.from_checkpoint("model.pt2", device="cuda")

Each interface uses its own neighbor list. Request only properties included
in the exported graph. Compare the same structure with the eager checkpoint
on the same device and at the same dtype. See :doc:`ase`, :doc:`torchSim`,
:doc:`nvalchemi` and :doc:`checkpoint`. :doc:`lammps` requires an ML-IAP loader.

Run a simulation
----------------

:doc:`ASE <ase>` and :doc:`TorchSim <torchSim>` use eager EQX operators by
default, including on CUDA. Pass ``execution="compile"`` to compile predictions
or ``execution="fused"`` to require a specialized CUDA plan. For repeated small
structures, supported plans compare direct evaluation and CUDA Graph replay
on the current device.

For a portable TACE checkpoint, keep the training output. For a CUDA
inference package, see :ref:`tace-export-tutorial`. To request a supported
FP32 whole-model package explicitly, use one of the following:

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --device cuda --backend optimized -o potential.pt2
   tace-export-lammps -m TACE-OAM-L --backend optimized-throughput -o potential.pt

Check energies, forces and stress against the original model on the same
structure. The second command exports a single-rank ML-IAP loader. For
multiple ranks see :doc:`lammps`.

.. _conv-weights-tutorial:

Export frozen radial convolution weights
----------------------------------------

Run from the repository root with a trained checkpoint or a registered model.
Select ``spline`` for cubic Hermite interpolation or ``sample`` to reconstruct
radial channels from selected activations. Omitting ``--conv-weights`` keeps
the native calculation.

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --conv-weights spline --device cpu -o model-spline.pt

Compare forces on the same structure before using the exported model:

.. code-block:: python

   from ase.io import read
   from tace.interface.ase import TACEAseCalc

   atoms = read("examples/data/liquid-64.xyz", index=0)
   atoms.calc = TACEAseCalc("TACE-OAM-L", device="cpu")
   native_forces = atoms.get_forces()
   atoms.calc = TACEAseCalc("model-spline.pt", device="cpu")
   print(abs(atoms.get_forces() - native_forces).mean(), "eV/Å")

To customize either method, pass its YAML file:

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --conv-weights examples/eval/conv_weights_spline.yaml -o model-spline.pt
   tace-export-eval -m TACE-OAM-L --conv-weights examples/eval/conv_weights_sample.yaml -o model-sample.pt

:download:`conv_weights_spline.yaml <../../../examples/eval/conv_weights_spline.yaml>`
uses a fixed grid. :download:`conv_weights_sample.yaml <../../../examples/eval/conv_weights_sample.yaml>`
also checks a force tolerance against the original checkpoint:

.. literalinclude:: ../../../examples/eval/conv_weights_sample.yaml
   :language: yaml

Set ``structures`` to a representative set for your model. Relative paths
are resolved from the YAML file. Omit ``validate`` to keep a fixed resolution.

The log reports componentwise force MAE and maximum error. The file is
written only after validation passes. To compile the accepted tables, use
``tace-export-eval -m model-sample.pt --backend aoti --device cuda -o model-sample.pt2``.
Do not pass ``--conv-weights`` again. For eager Python use, pass the same
method or YAML path as ``conv_weights`` to ``TACEAseCalc``.

.. important::

   These are inference artifacts. Use the original checkpoint for training
   or to change precision. Validation measures agreement on the supplied
   structures, not an error bound for unseen structures or for Hessians.

See :ref:`conv-weights-options` for the options. Both methods use the original
angular and cutoff operations. For background on radial tabulation see
`Symmetrix <https://github.com/wcwitt/symmetrix>`__,
`Symmetrix-XL <https://github.com/bonan-group/symmetrix-xl>`__ and
`JET-MLIPs <https://arxiv.org/abs/2611.31865>`__.

Python API
----------

.. autofunction:: tace.optimize
