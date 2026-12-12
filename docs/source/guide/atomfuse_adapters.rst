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

For energy, forces and stress with a released FP32 potential, use the frozen
plan on a model or on a TorchSim calculator's ``model``:

.. code-block:: python

   from tace.interface.torchsim import TACETorchSimCalc

   calc = TACETorchSimCalc("TACE-OAM-L", device="cuda", matmul="ieee")
   calc.model = optimize(calc.model, family="tace", frozen=True)

The same call accepts a raw TACE model after ``.eval().requires_grad_(False)``.
Eligible plans precompute weight projections. Keep the weights and matmul
precision fixed. TF32 and unsupported architectures retain the ordinary
plan. For ASE, use ``enable_atomfuse=True`` or apply ``optimize_calculator`` to
an existing calculator.

.. code-block:: python

   from tace.interface.ase import TACEAseCalc

   calc = TACEAseCalc("TACE-OAM-L", device="cuda", matmul="ieee", enable_atomfuse=True)

For repeated IEEE FP32 inference with the three released potentials, keep
one CUDA graph for energy, forces and stress. From an initialized ASE or
TorchSim calculator:

.. code-block:: python

   from atomfuse.targets.torch import ReplayPotential

   calc.model = ReplayPotential(calc.model)

``ReplayPotential`` also accepts a frozen TACE model and can be called
directly on a CUDA graph dictionary. Coordinates, cell, element types,
fidelity and edges are refreshed on every call. Outputs are detached and
can be kept across calls. Run it on the same thread and CUDA stream.
The first eligible frame captures the program and reserves extra device
memory. Large batches, empty edge lists and batches outside its capacity
use the frozen model without replay.

For a fixed neighbor list, bind the CUDA graph once and pass only positions
and lattice in angstroms. Rebind if the atom order, species, graph boundaries,
fidelity, neighbor indices or periodic image shifts change.

.. code-block:: python

   evaluate = calc.model.fixed_topology(graph)
   results = evaluate(graph["positions"], graph["lattice"])

On SM 12.0, frozen TACE-OAM-7M, TACE-OAM-L and TECE-OAM-RRA-1.0 can
group incoming CG messages by destination or ordered site pair. Equal
distances share radial rows only for identical ordered species. Each
periodic image keeps its own coordinate derivative. Fixed-topology replay
reuses the edge order and same-species reverse pairs, not the distances.
TECE retains separate rotary attention scores for every directed edge.

Set ``TACE_MEMORY_FIRST=1`` before creating the calculator or exporting a
package to skip this schedule and its additional projection caches.

Export a conservative inference package
---------------------------------------

For repeated energy, force and stress calculations with TACE-OAM-7M,
TACE-OAM-L or TECE-OAM-RRA-1.0, export once on the target NVIDIA CUDA
architecture. The package uses the checkpoint's radial functions and
FP32 IEEE model arithmetic. It does not require a new fit.
The frozen TECE rotary layers retain attention scores, cache a bounded
number of projected edge rows and recompute the remaining rows for forces
and stress. On dense graphs, attention projects query and key channels
once per atom before rotating them into each edge frame. Sparse graphs
and node tables above the memory budget use the edge projections.
TECE accumulates rotated messages directly at the receiving atoms. For the
force calculation it accumulates the two endpoint derivatives at their atoms.
With PyTorch deterministic algorithms enabled, those scatter operations
use separate rotation and reduction. Enabling this setting after export does
not guarantee bitwise reproducibility of the whole package. The frozen four-head attention
pullback contracts the receiver features once per node and computes the
score, cutoff, local-feature and rotation derivatives together per edge tile.
Large FP32 tiles on SM 12.0 GPUs write weighted features in local-order blocks
and read their gradients directly. Small tiles keep the packed layout.
Export on a device with the intended memory capacity.
Re-export after changing the frozen force graph. Packages that already
contain the saved-expansion pullback use its updated CUDA implementation
without re-export.

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --backend atomfuse -o oam-l-efs.pt2

Use the same package for raw TACE graph dictionaries, ASE or TorchSim:

.. code-block:: python

   from ase.build import bulk
   from tace.interface.ase import TACEAseCalc
   from tace.interface.torchsim import TACETorchSimCalc

   atoms = bulk("Cu", cubic=True) * (2, 2, 2)
   atoms.calc = TACEAseCalc("oam-l-efs.pt2", device="cuda", matmul="ieee")
   print(atoms.get_forces().shape)  # (32, 3)
   calc = TACETorchSimCalc("oam-l-efs.pt2", device="cuda", matmul="ieee")

The default batched export supports isolated atoms, changes in connectivity,
and independent cells in the same batch. A dynamic export from a single-graph
sample fixes the graph count to one and requires at least two atoms and two
directed edges. With ``--fixed-shapes``, all tensor shapes must match the
sample. For successive MD steps, use ``neighbor_skin=0.5`` if measured to be
faster for the chosen neighbor backend.

For repeated small batches, load the same dynamic package with CUDA Graph
replay. The graph count stays fixed and the number of edges may change
within the capture's capacity. Coordinates, cell, species and neighbors
are copied on every call. No prediction from the previous frame is reused.

.. code-block:: python

   from atomfuse.targets.ase import replay_calculator
   from atomfuse.targets.torch import load_replay

   atoms.calc = replay_calculator("oam-l-efs.pt2", device="cuda", matmul="ieee")
   model = load_replay("oam-l-efs.pt2", device="cuda")
   calc = TACETorchSimCalc(model, device="cuda", matmul="ieee")

The first eligible batch pays the capture cost. Batches outside its capacity
use the same compiled weights without replay. For a single calculation, load
the package directly.

For single-rank LAMMPS on CUDA, export an ML-IAP loader instead of passing
the ASE/TorchSim package to ``pair_style``:

.. code-block:: bash

   tace-export-lammps -m TACE-OAM-L --backend atomfuse-throughput -o oam-l-lmp.pt

Use ``pair_style mliap/kk unified oam-l-lmp.pt 0`` in the LAMMPS input.
Select ``--backend atomfuse`` when device memory is limiting; this export
includes a tiled path for large systems. Throughput and peak memory depend
on the system size. The 7M and OAM-L throughput kernels consume cached
radial weights in input edge order; edges need not be sorted by atom.
Uncached projections remain tiled. No re-export is required for packages
already using these cached-weight operators. See :doc:`lammps` for the
Kokkos launch command.

Re-export OAM-L with ``atomfuse-throughput`` to pack the initial species
features, radial projection parameters and element matrices for both energy
and force evaluation. This increases the size of the exported package.
On SM 12.0, the model also reuses identical radial rows
across directed edges. The key consists of the FP64 distance and
the ordered source and target species. Each edge retains its own harmonics
and force derivative. Small graphs and graphs with insufficient reuse use
the ordinary projection. If any interaction uses a ``spline`` or ``sample``
convolution-weight table, 7M and OAM-L keep the selected table for both
energy and forces instead of substituting the analytic radial model.

The TECE throughput loader selects the force graph from the directed edge count
and available device memory. Packages exported with saved rotary intermediates
can use this path for smaller systems on SM 12.0 GPUs without re-export.

Split a single structure across CUDA devices
--------------------------------------------

Export a dynamic package with an atomic energy ownership mask:

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --backend atomfuse --domains -o oam-l-domains.pt2

This package also works as a whole-graph potential in the ordinary ASE and
TorchSim interfaces above. Without an ownership mask all atoms contribute.

On two NVIDIA GPUs of the exported architecture, use the ASE calculator:

.. code-block:: python

   from ase.build import bulk
   from atomfuse.targets.ase import DomainCalculator
   import torch

   torch.set_float32_matmul_precision("highest")
   atoms = bulk("Cu", cubic=True) * (32, 8, 8)
   atoms.calc = DomainCalculator("oam-l-domains.pt2", devices=[0, 1])
   print(atoms.get_potential_energy(), atoms.get_forces().shape)  # eV, (8192, 3)

Each atomic energy is counted once. Its derivatives contribute to every atom
in its message-passing neighborhood. Each structure retains its original cell
for the stress. The calculator rebuilds the active CPU graph for each geometry.
Set ``neighbor_skin`` to reuse a candidate neighbor list.

Independent structures are grouped into calls bounded by atom and edge count.
Each keeps its own cell, periodic images, fidelity and stress. A large single
structure is partitioned across devices only when the resulting halos reduce
the edge workload. Set ``max_centers=4096`` to limit the number of owned atoms
per call. Halo atoms are *additional* to this limit and are never truncated.

For an existing TACE **CPU** graph dictionary, call
``DomainPotential(path, devices=[0, 1])(graph)`` from
``atomfuse.targets.domains``. If the directed connectivity and atom order
are unchanged, reuse the topology in RAM or in a new directory on an SSD:

.. code-block:: python

   from atomfuse.execution.host_domains import DomainTopology
   from atomfuse.targets.domains import DomainPotential

   potential = DomainPotential("oam-l-domains.pt2", devices=[0, 1])
   topology = DomainTopology(graph["edge_index"], graph["edge_shifts"], graph["ptr"],
                             directory="crystal-topology")
   result = potential(graph, topology=topology)
   print(result["forces"].shape)

In a new process, use ``DomainTopology.open("crystal-topology")``. The files
contain the directed periodic graph, not coordinates, activations or forces.
The initial neighbor list is built on the host. Rebuild the topology when
any active neighbor, periodic image offset or atom order changes. This Python
interface does not change the LAMMPS export or support long-range models.

Exchange boundary features across GPUs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For one large, connected crystal, use one process per NVIDIA GPU. Each rank
computes its incoming edges once per layer and exchanges boundary features
and their force derivatives through NCCL. Export the original FP32 weights:

.. code-block:: bash

   tace-export-eval -m TACE-OAM-L --backend atomfuse --exchange -o oam-l-exchange.pt2

With AlchemiOps installed, the following script builds the local edges on
each GPU from the current coordinates. Run ``python predict.py`` for one GPU
or ``torchrun --standalone --nproc-per-node=2 predict.py`` for two. Use GPUs
of the exported architecture. All ranks evaluate the same atoms in the same order.

.. code-block:: python

   import os
   import torch
   import torch.distributed as dist
   from ase.build import bulk
   from atomfuse.targets.ase import ExchangeCalculator

   torch.set_float32_matmul_precision("highest")
   if "LOCAL_RANK" in os.environ:
       torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
       dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
   atoms = bulk("Cu", cubic=True) * (16, 16, 16)
   atoms.calc = ExchangeCalculator("oam-l-exchange.pt2", neighborlist_backend="alchemiops")
   forces = atoms.get_forces()
   if not dist.is_initialized() or dist.get_rank() == 0:
       print(forces.shape)  # (16384, 3)
   if dist.is_initialized():
       dist.destroy_process_group()

For a prepared CPU graph, use
``ExchangePotential(path)(graph, topology=topology)`` from
``atomfuse.targets.exchange``. Energy and stress are available on every rank.
``node_ids`` identifies the owned rows of ``node_energy`` and ``forces``;
use ``gather=True`` to return them in global atom order on every rank.
Omit ``topology`` to build from coordinates using AlchemiOps. With
``neighbor_skin=0`` the ASE AlchemiOps path searches each spatial subdomain
and a cutoff-wide boundary region, without constructing a global CPU edge
list. Each rank still needs all atom positions and the cell. With nonzero
skin the ASE path reuses host candidate lists. Omit the ASE backend argument
to use Matscipy. Use the independent-domain calculator for batches, very
small structures or subdomains that require further tiling.

Regional plans
--------------

Pass ``regional_only=True`` to ``plan`` and ``optimize`` to select individual blocks even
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
