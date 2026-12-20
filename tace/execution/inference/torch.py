################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Device-resident energy, force and stress inference for frozen TACE models."""

from math import isqrt
from pathlib import Path

import torch

from ..planner import optimize_model as optimize
from ..registry import require_cuda
from ..replay import ReplayContext, TensorProgramReplay


def export(
    model, path, *, sample_data=None, fixed_shapes=False, domains=False, exchange=False
):
    """Export a frozen local TACE potential with conservative edge derivatives.

    Parameters
    ----------
    model : torch.nn.Module
        Released IEEE FP32 CUDA potential in evaluation mode with frozen weights.
        Requested outputs must be energy, forces or stress.
    path : str or pathlib.Path
        Output potential package (``.pt2``).
    sample_data : dict of str to torch.Tensor, optional
        Example CUDA batch in TACE graph layout. The default traces a batched graph.
    fixed_shapes : bool, optional
        Require the exact tensor shapes in ``sample_data``.
    domains : bool, optional
        Accept a boolean ownership mask for spatially partitioned energies and
        derivatives. Requires dynamic shapes and a batch with at least two graphs at export.
    exchange : bool, optional
        Export a rank-local package for ``ExchangePotential`` with forward and reverse
        ghost exchange. Uses its own dynamic trace and cannot be combined with ``domains``.

    Returns
    -------
    str
        Exported package path.

    Examples
    --------
    >>> from tace.execution.inference.torch import export
    >>> from tace.lightning import load_tace
    >>> model = load_tace("TACE-OAM-L", device="cuda", matmul="ieee").eval()  # doctest: +SKIP
    >>> path = export(model.requires_grad_(False), "potential.pt2")  # doctest: +SKIP
    """
    from tace.execution.compile.aot import export_graph, export_lammps_aotinductor
    from tace.execution.fusion.edge_forces import (
        FlatDomainForceModel,
        FlatEdgeForceModel,
    )

    if domains and (
        fixed_shapes or (sample_data is not None and len(sample_data["ptr"]) < 3)
    ):
        raise ValueError(
            "Domain export requires dynamic shapes and a batched sample. Omit sample_data to use the default."
        )
    if exchange and (domains or fixed_shapes or sample_data is not None):
        raise ValueError("Exchange export uses its own dynamic rank-local trace.")
    if (domains or exchange) and set(model.get_target_property()) != {
        "energy",
        "forces",
        "stress",
    }:
        raise ValueError("Domain export requires energy, forces and stress.")
    model = optimize(model, frozen=True)
    if not getattr(model, "_ase_frozen_force_model", False) or hasattr(
        model.readout_fn, "les"
    ):
        raise ValueError(
            "Edge-derivative export requires a supported frozen local FP32 potential and IEEE matmul."
        )
    if exchange:
        return export_lammps_aotinductor(model, path)
    return export_graph(
        model,
        path,
        sample_data,
        fixed_shapes=fixed_shapes,
        flat_model_type=FlatDomainForceModel if domains else FlatEdgeForceModel,
    )


class _GraphReplay(torch.nn.Module):
    keys = (
        "positions",
        "node_type",
        "batch",
        "ptr",
        "lattice",
        "pbc",
        "fidelity_idx",
        "edge_index",
        "edge_shifts",
    )

    def __init__(self, model, device, properties, bytes_per_edge):
        super().__init__()
        self.model = model
        self.properties = tuple(properties)
        self.context = ReplayContext(device)
        self.bytes_per_edge = bytes_per_edge
        self.program = None
        self.capacity = self.last_shape = None
        self.eval()

    def _allocate(self, data, nodes, edges, graphs):
        n = nodes + 1
        e = ((edges + max(8, isqrt(edges)) + 32) // 32) * 32
        self.capacity = n, e, graphs
        pos, index = data["positions"], data["edge_index"]
        index = index.new_empty(0, dtype=torch.int64)
        cell = pos.new_empty((graphs + 1, 3, 3), dtype=torch.float64)
        cell[-1] = torch.diag(cell.new_tensor([1.25, 1.5, 1.75]))
        pbc = torch.ones((graphs + 1, 3), device=pos.device, dtype=torch.bool)
        return dict(
            positions=cell.new_zeros(n, 3),
            node_type=index.new_zeros(n, dtype=torch.int64),
            batch=index.new_full((n,), graphs),
            ptr=index.new_full((graphs + 2,), n),
            lattice=cell,
            pbc=pbc,
            fidelity_idx=index.new_zeros(graphs + 1),
            edge_index=index.new_full((2, e), nodes),
            edge_shifts=index.new_ones(e, 3),
        )

    def _can_stage(self, data):
        return all(
            data[k].dtype in (torch.int32, torch.int64)
            for k in ("ptr", "batch", "edge_index", "edge_shifts")
        )

    def _stage(self, dst, data, n, e, g):
        # All padding belongs to a separate periodic graph. No real neighborhood
        # contains a dummy edge, including a one-atom graph in a mixed batch.
        if self.last_shape != (n, e):
            dst["positions"][n:].zero_()
            dst["node_type"][n:].zero_()
            dst["batch"][n:].fill_(g)
            extra = self.capacity[0] - n
            size = self.capacity[1] - e
            dummy = torch.arange(size, device=dst["edge_index"].device) % extra + n
            dst["edge_index"][:, e:].copy_(dummy.expand(2, -1))
            dst["edge_shifts"][e:].fill_(1)
            self.last_shape = n, e
        for k in ("positions", "batch"):
            dst[k][:n].copy_(data[k])
        types = data.get("node_type")
        if types is None:
            numbers = data["atomic_numbers"]
            if numbers.device != self.context.device or numbers.ndim != 1:
                raise ValueError(
                    "atomic_numbers must be a vector on the replay device."
                )
            types = self.element_indices.index_select(0, numbers)
        dst["node_type"][:n].copy_(types)
        dst["ptr"][:-1].copy_(data["ptr"])
        dst["lattice"][:g].copy_(data["lattice"])
        pbc = data.get("pbc")
        if pbc is None:
            # Without a PBC mask the native model uses all three stress axes.
            dst["pbc"][:g].fill_(True)
        else:
            dst["pbc"][:g].copy_(pbc)
        if data.get("fidelity_idx") is not None:
            dst["fidelity_idx"][:g].copy_(data["fidelity_idx"])
        else:
            dst["fidelity_idx"][:g].fill_(self.model.get_fidelity_idx())
        dst["edge_index"][:, :e].copy_(data["edge_index"])
        dst["edge_shifts"][:e].copy_(data["edge_shifts"])

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward(self, data):
        """Evaluate a TACE graph or batch of independent graphs.

        Parameters
        ----------
        data : dict of str to torch.Tensor
            CUDA graph inputs in TACE layout. Positions and lattice are in angstroms.

        Returns
        -------
        dict of str to torch.Tensor
            Requested energy (eV), forces (eV/angstrom) and stress (eV/angstrom³).
        """
        if self.training:
            raise ValueError("ReplayPotential is inference-only.")
        self.context.check()
        n, e, g = (
            len(data["positions"]),
            data["edge_index"].shape[1],
            len(data["ptr"]) - 1,
        )
        for key in self.keys:
            value = data.get(key)
            if value is not None and value.device != self.context.device:
                raise ValueError(f"{key} must be on {self.context.device}.")
        if data.get("node_type") is not None and (
            data["node_type"].dtype != torch.int64 or data["node_type"].ndim != 1
        ):
            raise TypeError("node_type must be a one-dimensional int64 tensor.")
        if not self._can_stage(data):
            return self._direct(data)
        if not n or not e or "edge_pair_rows" in data or "edge_pair_inverse" in data:
            return self._direct(data)
        if n > 1024 or e > 65_536:
            self.program = self.capacity = self.last_shape = None
            return self._direct(data)
        if self.program is None:
            free, _ = torch.cuda.mem_get_info(self.context.device)
            if 2 * (e * self.bytes_per_edge + (128 << 20)) > free:
                return self._direct(data)
            buffers = self._allocate(data, n, e, g)
            self._stage(buffers, data, n, e, g)
            self.program = TensorProgramReplay(
                self._run,
                tuple(buffers[k] for k in self.keys),
                context=self.context,
                owner=self.model,
            )
        else:
            nodes, edges, graphs = self.capacity
            if g != graphs or n >= nodes or e > edges - (nodes - n) or n < nodes // 2:
                return self._direct(data)
            self._stage(
                dict(zip(self.keys, self.program.inputs, strict=True)), data, n, e, g
            )
        result = self.program.replay_staged()
        return {
            k: (
                type(v)(layer[:n] for layer in v)
                if k == "descriptors"
                else v[
                    : n if k in ("forces", "node_energy", "scalar_descriptor") else g
                ]
            )
            for k, v in zip(self.properties, result, strict=True)
        }


class ReplayPotential(_GraphReplay):
    """Evaluate a frozen TACE potential with one reusable CUDA graph.

    Parameters
    ----------
    model : torch.nn.Module
        TACE-OAM-7M, TACE-OAM-L or TECE-OAM-RRA-1.0 in CUDA evaluation mode,
        with frozen FP32 weights and IEEE matmul. The outputs are the requested
        energy, forces and stress, detached from autograd.

    Examples
    --------
    >>> from tace.execution.inference.torch import ReplayPotential
    >>> from tace.interface.torchsim import TACETorchSimCalc
    >>> calc = TACETorchSimCalc("TACE-OAM-L", device="cuda", matmul="ieee")  # doctest: +SKIP
    >>> calc.model = ReplayPotential(calc.model)  # doctest: +SKIP
    """

    def __init__(self, model):
        from .adaptive import AdaptiveInference

        if isinstance(model, AdaptiveInference):
            model = model.eager_model()
        model = optimize(model, frozen=True)
        if not getattr(model, "_ase_frozen_force_model", False):
            raise ValueError(
                "Replay requires a supported frozen FP32 TACE potential and IEEE matmul."
            )
        super().__init__(
            model,
            next(model.parameters()).device,
            model.get_target_property(),
            500_000
            if hasattr(model.readout_fn.representation, "head_widths")
            else 65_536,
        )
        self.register_buffer(
            "element_indices",
            model.get_torch_element().lookup_table.to(self.context.device),
            persistent=False,
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def fixed_topology(self, data):
        """Capture inference for fixed species, neighbor indices and image shifts.

        Parameters
        ----------
        data : dict of str to torch.Tensor
            TACE graph on the replay device. Rebind after neighbor-list changes.

        Returns
        -------
        TensorProgramReplay
            Callable accepting positions and lattice in angstroms with the
            original shapes and returning the requested property dictionary.

        Examples
        --------
        >>> replay = ReplayPotential(model).fixed_topology(graph)  # doctest: +SKIP
        >>> result = replay(graph["positions"], graph["lattice"])  # doctest: +SKIP
        """
        from tace.execution.fusion.common import shared_parameter_copy

        self.context.check()
        model = shared_parameter_copy(self.model)
        fields = model.prepare_property_data(data)
        fixed = {
            key: fields[key].detach().clone()
            for key in self.keys
            if key not in ("positions", "lattice") and fields.get(key) is not None
        }
        rep = model.readout_fn.representation
        if hasattr(rep, "bind_topology"):
            rep.bind_topology(fixed)

        def run(positions, lattice):
            with torch.enable_grad():
                result = model(dict(fixed, positions=positions, lattice=lattice))
            return {key: result[key].detach() for key in self.properties}

        return TensorProgramReplay(
            run, (data["positions"], data["lattice"]), context=self.context
        )

    def _run(self, *inputs):
        with torch.enable_grad():
            result = self.model(dict(zip(self.keys, inputs, strict=True)))
        return tuple(self.output(result, k) for k in self.properties)

    @staticmethod
    def output(result, key):
        value = result[key]
        if key == "descriptors":
            return type(value)(layer.detach() for layer in value)
        return value.detach()

    def _direct(self, data):
        with torch.enable_grad():
            result = self.model(data)
        return {k: self.output(result, k) for k in self.properties}


class _CompiledGraphReplay(_GraphReplay):
    @classmethod
    def supports(cls, package):
        return (
            not package.fixed_inputs
            and package.model_dtype == torch.float32
            and package.metadata.get("tace_independent_efs") == "1"
            and int(package.metadata.get("tace_export_num_graphs", 1)) > 1
            and set(package.input_keys) == set(cls.keys)
            and set(package.output_keys)
            <= {"energy", "node_energy", "forces", "stress"}
        )

    def __init__(self, package, device):
        super().__init__(package.compiled_model, device, package.output_keys, 500_000)
        self.input_keys = package.input_keys
        self.order = tuple(self.keys.index(k) for k in self.input_keys)

    def _can_stage(self, data):
        # Do not silently cast inputs of a package traced with different dtypes.
        return (
            data["positions"].dtype == data["lattice"].dtype == torch.float64
            and data["pbc"].dtype == torch.bool
            and all(
                data[k].dtype == torch.int64
                for k in ("batch", "ptr", "fidelity_idx", "edge_index", "edge_shifts")
            )
        )

    def get_metadata(self):
        return self.model.get_metadata()

    def _run(self, *inputs):
        out = self.model(*(inputs[i] for i in self.order))
        return (out,) if isinstance(out, torch.Tensor) else tuple(out)

    def _direct(self, data):
        return dict(
            zip(self.properties, self._run(*(data[k] for k in self.keys)), strict=True)
        )

    def forward(self, *inputs):
        data = dict(zip(self.input_keys, inputs, strict=True))
        result = super().forward(data)
        return tuple(result[k] for k in self.properties)


class _SingleShapeRunner:
    """Own exactly one single-threaded AOTI runner and at most one CUDA graph."""

    def __init__(self, runner, device, input_keys):
        self.runner, self.device = runner, device
        self.context = ReplayContext(device)
        self.positions = input_keys.index("positions")
        self.edge_index = input_keys.index("edge_index")
        self.allow_empty_edges = "direct_hessian_edge_pairs" in input_keys
        self.replay = self.signature = None

    def get_metadata(self):
        return self.runner.get_metadata()

    @torch.no_grad()
    def __call__(self, *inputs):
        self.context.check()
        if any(
            not isinstance(x, torch.Tensor)
            or x.device != self.device
            or x.layout != torch.strided
            for x in inputs
        ):
            raise ValueError(
                "All canonical graph inputs must be strided tensors on the selected CUDA device."
            )
        if inputs[self.positions].size(0) < 2 or (
            not self.allow_empty_edges and not inputs[self.edge_index].size(1)
        ):
            raise ValueError(
                "This TACE graph package requires at least two atoms and a supported edge count; use an eager calculator for isolated atoms."
            )
        signature = tuple((x.shape, x.stride(), x.dtype) for x in inputs)
        if self.replay is None:
            self.replay = TensorProgramReplay(self.runner, inputs, context=self.context)
            self.signature = signature
        if signature == self.signature:
            return self.replay(*inputs)
        # N/E or a derived reciprocal-pair count may change even during MD.
        # Do not reuse stale edges, capture more graphs or load another runner.
        return self.runner(*inputs)


def load_replay(path, *, device="cuda", matmul=None):
    """Load a compiled TACE graph potential with one reusable CUDA graph.

    Parameters
    ----------
    path : str or pathlib.Path
        TACE graph package. A dynamic, batched TACE execution E/F/S export can replay
        different edge counts. Other packages replay matching tensor signatures.
    device : str or torch.device, optional
        CUDA device. Use the creating thread and stream for inference.
    matmul : {"ieee", "tf32"}, optional
        TACE inference matmul policy. Use IEEE for frozen FP32 exports.

    Returns
    -------
    torch.nn.Module
        TACE graph model for raw PyTorch, ASE or TorchSim inputs.

    Examples
    --------
    >>> from tace.execution.inference.torch import load_replay
    >>> model = load_replay("potential.pt2")  # doctest: +SKIP
    """
    from tace.execution.compile.aot import load_aotinductor
    from tace.utils.env import set_tf32

    if not isinstance(path, (str, Path)) or Path(path).suffix.lower() != ".pt2":
        raise TypeError("Provide a TACE graph .pt2 path.")
    device = torch.device(device)
    require_cuda(device)
    with torch.cuda.device(device):
        device = torch.device("cuda", torch.cuda.current_device())
        model = load_aotinductor(path, device, single_threaded=True)
        set_tf32(matmul=matmul)
        model.compiled_model = (
            _CompiledGraphReplay(model, device)
            if _CompiledGraphReplay.supports(model)
            else _SingleShapeRunner(model.compiled_model, device, model.input_keys)
        )
    return model.eval()
