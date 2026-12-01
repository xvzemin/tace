.. _acceleration-tutorial:

Accelerate training and inference
=================================

Choose the command by what you need to keep: **a training checkpoint** or
**a compiled model for inference**. Enabling compilation while training
does not create a deployable package.

Train with EQX
--------------

EQX is enabled by default. Start with ``tace-train -cn tace.yaml``. To
additionally compile supported training operations, use the same YAML:

.. code-block:: bash

   TACE_USE_COMPILE=1 tace-train -cn tace.yaml

Both commands produce the same kind of training checkpoint. When comparing
epoch times, exclude initial compilation. Live compilation is not supported
for LES; use the :doc:`LES recipe <les>` for its supported export.

.. _eqx-streaming:

Memory and backend selection
----------------------------

EQX prioritizes throughput by default. To stream the full radial MLP in
supported convolutions, set ``TACE_MEMORY_FIRST=1``. To use
`OpenEquivariance <https://github.com/PASSIONLab/OpenEquivariance>`__ in place
of EQX, install the :doc:`extra </install/install>` and set
``TACE_USE_EQX=0 TACE_USE_OEQ=1``. See :doc:`environment_variables` for
other backends and precision controls.

For a supported **model-specific CUDA training plan**, use the same YAML:

.. code-block:: bash

   tace-fast-train -cn tace.yaml

This command always enables compilation, matrix weights and EQX; it ignores
the corresponding three environment switches. Use ``tace-train`` for the
general training path. For the plan interface,
see :doc:`foundation_adapters`.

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

For a numerical check, run the same structure with the eager checkpoint,
on the same device and at the same dtype. :doc:`torchSim` also accepts
compiled packages. LAMMPS needs an ML-IAP loader: use :doc:`lammps` instead.
See :doc:`checkpoint` for noncompiled exports.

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

   atoms = read("example/data/liquid-64.xyz", index=0)
   atoms.calc = TACEAseCalc("TACE-OAM-L", device="cpu")
   native_forces = atoms.get_forces()
   atoms.calc = TACEAseCalc("model-spline.pt", device="cpu")
   print(abs(atoms.get_forces() - native_forces).mean(), "eV/Å")

To customize either method, pass its YAML file:

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --conv-weights example/eval/conv_weights_spline.yaml -o model-spline.pt
   tace-export-eval -m TACE-OAM-L --conv-weights example/eval/conv_weights_sample.yaml -o model-sample.pt

:download:`conv_weights_spline.yaml <../../../example/eval/conv_weights_spline.yaml>`
uses a fixed grid. :download:`conv_weights_sample.yaml <../../../example/eval/conv_weights_sample.yaml>`
also checks a force tolerance against the original checkpoint:

.. literalinclude:: ../../../example/eval/conv_weights_sample.yaml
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
