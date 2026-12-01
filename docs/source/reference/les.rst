LES outputs and export support
==============================

For training see :doc:`/guide/les`. Options are under
``model.config.long_range.les`` in the :doc:`model configuration </guide/details/model>`.

Outputs
-------

An enabled TACE-LES model adds these entries to the normal output dictionary:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Key
     - Description
   * - ``les_energy``
     - Per-graph long-range energy. This is included in the returned total
       ``energy``.
   * - ``les_latent_charges``
     - Per-atom permanent plus optional induced latent charge.
   * - ``les_latent_dipoles``
     - Per-atom permanent plus optional induced latent dipole.
   * - ``les_latent_quads``
     - Per-atom Cartesian quadrupole supplied to LES.
   * - ``les_latent_alphas``
     - Per-atom scalar or Cartesian polarizability supplied to LES.
   * - ``les_latent_kappas``
     - Per-atom induced-charge coefficient supplied to LES.
   * - ``les_born_effective_charges``
     - BEC when runtime ``compute_bec`` is enabled; otherwise ``None``.

``node_energy`` remains only the short-range atomic contribution.
A global Ewald energy has no unique atomic partition in this interface.

Electric fields are supplied with shape ``[num_graphs, 3]``. By default,
``batch_external_field`` is ``True`` and each graph uses its own field. Set it
to ``False`` when every graph shares one field; TACE-LES then uses the first
row and evaluates the batch in parallel:

.. code-block:: python

  model.readout_fn.les.batch_external_field = False

If you need to export Born effective charges (BECs) using LES during the 
``val/test`` stage, you can access the LES module through interfaces 
such as ASE or TorchSim and modify the BEC-related parameters within the module.

.. code-block:: python

  from tace.lightning import load_tace

  model = load_tace("model.pt", device="cuda")
  model.eval()

  upstream_les = model.readout_fn.les.les
  upstream_les.compute_bec = True
  upstream_les.bec_output_index = None

  output = model(batch)
  bec = output["les_born_effective_charges"]

Compatibility in TACE
---------------------

Frozen graph inference is supported for the charge-only LES 0.2.0 solver on
standard nonmagnetic ``SphericalTACE`` and ``CartesianTACE`` models.
Set ``is_periodic: true`` in the LES
arguments and use energy, optionally with forces and/or stress. For example:

.. code-block:: console

   tace-export-eval -m model.pt --backend aoti --device cpu -o periodic.pt2

Every input structure must have all three PBC flags set and a finite,
right-handed cell with positive volume. The cells may differ between
structures or calls; they are not frozen to the export sample. Do not supply
external electric/magnetic fields or atomic spins. TACE's graph loader checks
the cell and PBC on CPU or asynchronously on CUDA. Direct callers of the raw
CUDA package must enforce these preconditions themselves. Loading the
resulting CPU or CUDA package does not require LES. With the default dynamic
export, atom and edge counts can vary (at least two atoms and one edge per
batch). The default two-graph export sample also permits the graph count to
vary, including one graph. Exporting with a single-graph sample fixes the
graph count at one; ``--fixed-shapes`` fixes all input shapes.

``energy`` includes the long-range contribution, with forces and stress
derived from that total. As in eager TACE, ``node_energy`` contains only the
short-range contributions and need not sum to ``energy``.

Foundation's explicit-gradient ``targets.aoti.export_training`` supports the
same solver on **spherical** models for **single-rank CUDA** E/F/S
training. Cartesian LES support is frozen inference only. Use a training-mode
model and a supported TACE loss; the package takes live parameters and buffers
and returns the full loss gradients, including derivatives through forces and
stress. By default it uses fixed shapes; with ``dynamic_shapes=True`` the atom
and edge counts may change while the number of graphs stays fixed. Load it
through ``targets.aoti.load_training`` to enforce the physical input contract
before launching CUDA kernels; a bare AOTInductor binary assumes valid
periodic inputs. Distributed execution and replay are not supported for this
solver.

Neither graph export path enables LES for live ``TACE_USE_COMPILE``
or LAMMPS deployment. BECs, induced or higher multipoles,
field/spin embeddings, and other long-range solver configurations remain
outside the frozen graph contract.
