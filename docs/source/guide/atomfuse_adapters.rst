AtomFuse execution plans
========================

An AtomFuse plan selects how a loaded model runs. TACE-OAM-7M, TACE-OAM-L
and TECE-OAM-RRA-1.0 have whole-model inference and training plans. For
other TACE architectures, AtomFuse can replace individual blocks and leave
unmatched blocks on their original implementation. See :ref:`install-atomfuse`
for installation.

Inspect and apply a plan
------------------------

Inspect the architecture without changing the model. This also works on CPU:

.. code-block:: python

   from atomfuse.models.tace import plan
   from tace.lightning import load_tace

   model = load_tace("TACE-OAM-7M", device="cpu").eval()
   report = plan(model, task="inference")
   print(report.schedule)  # tace_oam_7m

To use the plan, load the model on the execution device and keep the module
returned by :func:`atomfuse.optimize`:

.. code-block:: python

   from atomfuse import optimize

   model = load_tace("TACE-OAM-7M", device="cuda").eval()
   model = optimize(model, family="tace", task="inference")

Pass ``regional_only=True`` to both calls to select individual blocks even
when a whole-model plan exists. For a regional plan, ``report.regions``
lists each block's ``module_path``, ``provider`` and ``reason``.
If no plan applies, requesting optimization raises an error.

For a model loaded with another library, pass its adapter name as
``family``: ``mace``, ``nequip``, ``sevennet``, ``equflash`` or ``prophet``.
These `adapters <https://github.com/xvzemin/tace/tree/main/atomfuse/adapters>`__
replace supported operators in the host model. They do not select a TACE
training or deployment plan.

.. _atomfuse-lightning-training:

Train with a plan
-----------------

Run ``tace-fast-train`` in the directory containing your training YAML. For
example, with the 3BPA training set at ``~/dataset/3BPA/train_300K.xyz``,
start from the repository root:

.. code-block:: bash

   cd examples/train/benchmark/3BPA
   tace-fast-train -cn o3.yaml

The startup log reports the selected schedule. For this example, check
``val/forces_rmse`` in the validation log. For ordinary TACE training, use
:doc:`tace-train <acceleration>`.

A matching TACE-OAM-XL-v2 configuration reports ``Fast training schedule:
oam_v2``. This schedule trains jointly on energy, forces and stress using
FP32 model tensors and TF32 matrix multiplication. The architecture, loss
and optimizer determine the match.

Under ``model.config``, configure depth with ``num_layers`` and node width
with ``num_channel``. Set ``atomic_basis.num_hidden_channel`` for the CGTP
interaction width and ``product_basis.num_hidden_channel`` for the product
width. Each internal width accepts a positive integer, ``null`` to follow
``num_channel``, or a list with one entry per layer. These fields retain the
configured interaction and product types.

``layer_norm.pre_norm_type`` and ``layer_norm.final_norm_type`` each accept
``merge_rms_norm`` or ``null``. Set either to ``null`` to omit that
normalization; setting both to ``null`` disables both stages.

The shared layers are :class:`equivariantx.nn.SigmaReparam` and
:class:`equivariantx.nn.IrrepSigmaReparam`; TACE adapts its channel maps to them.
Set ``model.config.sigma_reparam: true`` to enable σReparam for continuous
linear maps outside readout heads. It is disabled by default. Each complete
irrep channel block has a learned spectral scale; element lookup tables and
physical constants retain their original parameterization. Nonlinear CGTP
uses separate ``linear_up`` factor and ``linear_gate`` gate projections.
Spectral scales start at one.
Feature normalization remains independently configurable.

Ordinary training and ``tace-fast-train`` update the singular vectors once
after each optimizer step. Forward evaluation, force differentiation and
CUDA Graph replay read these buffers without updating them. Checkpoints
retain the scales and vectors; EMA evaluation temporarily refreshes the
vectors for the averaged weights. ``tace-export-eval`` folds the scales into
ordinary weights for inference.

For a custom optimizer loop, call
``tace.models.sigma_reparam.update_sigma_reparam(model)`` after ``optimizer.step()``.
The implementation follows
`σReparam <https://proceedings.mlr.press/v202/zhai23a/zhai23a.pdf>`_.

Deployment targets
------------------

* **ASE:** Apply :func:`atomfuse.targets.ase.optimize_calculator` once to a
  loaded CUDA calculator, then request energy, forces or stress through ASE.
  The `AtomFuse README <https://github.com/xvzemin/tace/tree/main/atomfuse>`__
  gives a complete two-atom example.
* **AOTInductor:** For a CUDA ``torch.export.ExportedProgram``, use
  ``atomfuse.targets.aoti.export`` to write an inference ``.pt2``.
  For a supported model, objective and sample batch, ``export_training``
  packages the loss and its parameter gradients instead. See the
  `AOTI API <https://github.com/xvzemin/tace/blob/main/atomfuse/targets/aoti.py>`__
  or :ref:`export an ordinary TACE checkpoint <tace-export-tutorial>`.
* **LAMMPS ML-IAP:** The ``atomfuse`` and ``atomfuse-throughput`` export
  backends use one MPI rank and FP32. For supported multi-rank models use
  ``atomfuse-regional-mpi``. Check the exported loader with :doc:`lammps`.

Python API
----------

.. dropdown:: Planning and model conversion

   .. autofunction:: atomfuse.models.tace.plan

   .. autofunction:: atomfuse.optimize

.. dropdown:: ASE calculator

   .. autofunction:: atomfuse.targets.ase.optimize_calculator
