"""Fused local frame, radial, gate and aggregation operations for UV convolutions."""

from functools import wraps
from weakref import WeakKeyDictionary

import torch

from equivariantx.utils.layout import check_layout, feature_layout

from ...nn.linear import flat_weights
from ...ops import config, resolve_backend
from ...ops.common.gate import gate_program
from ...ops.common.linear import linear_program, path_scale_rows, path_scales
from ...ops.common.torch.linear import linear_layout
from ...ops.precision import validate_module_precision
from ...ops.torch.o2 import wigner as torch_wigner
from ...ops.torch.o2.uv import convolution as torch_kernel
from ...utils.frame_program import frame_description, rotate
from ...utils.metadata import parse_metadata
from ...utils.program import Program
from ..layout import irrep_layout
from ..wigner import WignerD
from .transverse import TransverseFrame


def cached_program(method):
    """Cache static descriptions without owning the module or its tensors."""
    owners = WeakKeyDictionary()

    @torch.compiler.assume_constant_result
    @wraps(method)
    def lookup(module, *args, **kwargs):
        entries = owners.get(module)
        if entries is None:
            entries = {}
            owners[module] = entries
        key = module.backend, args, tuple(kwargs.items())
        if key not in entries:
            if len(entries) >= 64:
                entries.clear()
            entries[key] = method(module, *args, **kwargs)
        return entries[key]

    return lookup


def linear_description(linear, transverse=False):
    return linear_layout(
        [(dim, mul) for dim, mul, _ in irrep_layout(linear.irreps_in, transverse)],
        [(dim, mul) for dim, mul, _ in irrep_layout(linear.irreps_out, transverse)],
        linear.instructions,
    )


class UvO2TensorProductConv(torch.nn.Module):
    """Mix and aggregate local O(2) features.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    frame_in, frame_out : LocalFrame
        Node input and output representations.
    linears : sequence of equivariantx.o2.Linear
        Channel maps, with one more entry than ``gates``. The first map
        receives the radially weighted local inputs.
    gates : sequence of equivariantx.o2.Gate
        Scalar activations and gates between consecutive channel maps.
    frame_edge : LocalFrame, optional
        Additional edge representation, e.g. magnetic tensor-product features.
    use_target : bool, optional
        If True (default), concatenate target and source channels per irrep.
        If False, gather only the source. Optional edge channels are appended
        in either case. Radial inputs are independent of this choice;
        messages are always summed at the target.
    backend : {None, "cuda", "torch"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CUDA streams edge tiles and recomputes intermediates for derivatives.
        ``"torch"`` uses PyTorch operations and automatic differentiation.
    radial_mode : {"full", "last"}, optional
        ``"last"`` evaluates hidden layers with Torch and fuses the final
        projection and its pointwise tail into the edge program.
        ``"full"`` (default) streams all radial layers and recomputes their
        activations during differentiation. CUDA remains tiled during compilation.
    with_transverse : bool or None, optional
        Use direction-only transverse couplings (True) or packed Wigner
        matrices (False). By default, a single source-only Linear without
        edge features uses packed matrices on the optimized Torch GPU backend.
        Other configurations default to transverse couplings.

    Examples
    --------
    >>> import torch
    >>> import equivariantx as eqx
    >>> frame = eqx.o2.LocalFrame("2x0e + 2x1o")
    >>> gate = eqx.o2.Gate("4x0e", [torch.nn.functional.silu],
    ...                "2x0e", [torch.sigmoid], "2x1m")
    >>> inputs = (frame.irreps_out + frame.irreps_out).regroup()
    >>> up = eqx.o2.Linear(inputs, gate.irreps_in)
    >>> down = eqx.o2.Linear(gate.irreps_out, frame.irreps_out)
    >>> layer = eqx.o2.UvO2TensorProductConv(
    ...     frame, [up, down], [gate], frame, backend="torch",
    ... )
    >>> features = torch.randn(3, frame.input_dim)
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> vectors = torch.randn(4, 3)
    >>> weights = torch.randn(4, layer.weight_numel)
    >>> parameters = [up.weight, up.bias, down.weight, down.bias]
    >>> layer(features, None, weights, edge_index, None, None,
    ...       torch.ones(4, 1), parameters, vectors=vectors).shape
    torch.Size([3, 8])
    >>> middle = eqx.o2.Linear(gate.irreps_out, gate.irreps_in)
    >>> deeper = eqx.o2.UvO2TensorProductConv(
    ...     frame, [up, middle, down], [gate, gate], frame, backend="torch",
    ... )
    >>> linear = eqx.o2.Linear(frame.irreps_out, frame.irreps_out)
    >>> source_only = eqx.o2.UvO2TensorProductConv(
    ...     frame, [linear], [], frame, use_target=False, backend="torch",
    ... )
    >>> source_only.weight_numel == frame.irreps_out.num_irreps
    True
    """

    def __init__(
        self,
        frame_in,
        linears,
        gates,
        frame_out,
        *,
        frame_edge=None,
        use_target=True,
        backend=None,
        radial_mode="full",
        with_transverse=None,
        layout="ir_mul",
    ):
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        if type(use_target) is not bool:
            raise TypeError("use_target must be a boolean.")
        self.use_target = use_target
        if radial_mode not in ("last", "full"):
            raise ValueError("radial_mode must be last or full.")
        self.radial_mode = radial_mode
        linears, gates = tuple(linears), tuple(gates)
        if not linears or len(linears) != len(gates) + 1:
            raise ValueError("Supply one more Linear than Gate.")
        self.auto_packed = (
            with_transverse is None
            and backend == "torch"
            and not use_target
            and frame_edge is None
            and not gates
        )
        self.with_transverse = with_transverse is not False
        local_inputs = frame_in.irreps_out
        if use_target:
            local_inputs = local_inputs + frame_in.irreps_out
        if frame_edge is not None:
            local_inputs += frame_edge.irreps_out
        if linears[0].irreps_in != local_inputs.regroup():
            raise ValueError(f"First Linear input must be {local_inputs.regroup()}.")
        if linears[-1].irreps_out != frame_out.irreps_out or any(
            before.irreps_out != gate.irreps_in or after.irreps_in != gate.irreps_out
            for before, gate, after in zip(linears, gates, linears[1:])
        ):
            raise ValueError("Linear, gate and frame representations do not match.")
        self.frames = tuple(
            frame_description(f) if f is not None else None
            for f in (frame_in, frame_edge, frame_out)
        )
        degree = max(f.lmax for f in (frame_in, frame_edge, frame_out) if f is not None)
        self.degree = degree
        self.wigner = WignerD(degree, degree, backend=backend)
        self.transverse_frames = torch.nn.ModuleList(
            TransverseFrame(f, backend)
            if self.with_transverse and f is not None and f.basis_change
            else None
            for f in (frame_in, frame_edge, frame_out)
        )
        self.input_dim, self.edge_dim = (
            frame_in.input_dim,
            frame_edge.input_dim if frame_edge is not None else 0,
        )
        self.output_dim = frame_out.input_dim
        self.irreps_in = linears[0].irreps_in
        self.node_irreps = frame_in.irreps_out
        self.edge_irreps = frame_edge.irreps_out if frame_edge is not None else ()
        self.irreps_out = frame_out.irreps_out
        self.linears = tuple(linear_description(layer) for layer in linears)
        self.linear_weight_shapes = tuple(layer.weight_shapes for layer in linears)
        self.path_scales = tuple(
            path_scales(description) for description in self.linears
        )
        self.scale_rows = tuple(
            path_scale_rows(blocks) if backend == "cuda" else ()
            for blocks in self.path_scales
        )
        for layer, rows in enumerate(self.scale_rows):
            if rows:
                self.register_buffer(
                    f"scale_rows_{layer}",
                    torch.tensor(rows, dtype=torch.get_default_dtype()),
                    persistent=False,
                )
        self.transverse_linears = (
            tuple(linear_description(layer, True) for layer in linears)
            if self.with_transverse
            else ()
        )
        self.gates = tuple(gate_program(gate, blocks=True) for gate in gates)
        self.gate_layouts = tuple(
            torch_kernel.gate_layout(gate)
            if backend == "torch" and radial_mode == "full"
            else None
            for gate in gates
        )
        self.transverse_gates = (
            tuple(gate_program(gate, True, blocks=True) for gate in gates)
            if self.with_transverse
            else ()
        )
        self.weight_numel = self.irreps_in.num_irreps
        self.layout = check_layout(layout)
        self.node_layout = feature_layout(
            frame_in.irreps_in, self.layout, "ir_mul", self.backend
        )
        self.edge_layout = feature_layout(
            frame_edge.irreps_in if frame_edge is not None else (),
            self.layout,
            "ir_mul",
            self.backend,
        )
        self.output_layout = feature_layout(
            frame_out.irreps_in, self.layout, "ir_mul", self.backend
        )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for layer, rows in enumerate(self.scale_rows):
            if rows:
                factors = getattr(self, f"scale_rows_{layer}")
                if factors.dtype == torch.float64:
                    factors.copy_(factors.new_tensor(rows))
        return self

    @cached_program
    def prepare_program(
        self,
        local_dim,
        global_dim,
        packed=False,
        transverse=False,
        blocks=False,
        target_slot=0,
    ):
        program = Program()
        if transverse:
            width = sum(
                dim * mul for dim, mul, _ in irrep_layout(self.node_irreps, True)
            )
            source = program.input(0, "edge", width)
            target = program.input(1, "edge", width) if self.use_target else None
            edge_slot = 1 + self.use_target
            magnetic = program.input(
                edge_slot,
                "edge",
                sum(dim * mul for dim, mul, _ in irrep_layout(self.edge_irreps, True)),
            )
            weight = program.input(edge_slot + 1, "edge", self.weight_numel)
        else:
            node = program.input(0, "source", self.input_dim)
            edge = program.input(1, "edge", self.edge_dim)
            weight = program.input(2, "edge", self.weight_numel)
            wigner = program.input(3, "edge", local_dim * global_dim)
            source = rotate(
                program,
                self.frames[0],
                node,
                wigner,
                local_dim,
                global_dim,
                packed=packed,
                native=self.backend == "cuda",
            )
            target = (
                rotate(
                    program,
                    self.frames[0],
                    program.input(target_slot, "target", self.input_dim),
                    wigner,
                    local_dim,
                    global_dim,
                    packed=packed,
                    native=self.backend == "cuda",
                )
                if self.use_target
                else None
            )
            magnetic = (
                rotate(
                    program,
                    self.frames[1],
                    edge,
                    wigner,
                    local_dim,
                    global_dim,
                    packed=packed,
                    native=self.backend == "cuda",
                )
                if self.frames[1]
                else None
            )
        outputs, offset = [], 0
        fields = [
            (feature, tuple(zip(irreps, irrep_layout(irreps, transverse))))
            for feature, irreps in (
                (target, self.node_irreps),
                (source, self.node_irreps),
                (magnetic, self.edge_irreps),
            )
            if feature is not None and irreps
        ]
        for (mul, ir), (dim, _, start) in zip(
            self.irreps_in, irrep_layout(self.irreps_in, transverse)
        ):
            if not self.use_target and not self.edge_irreps:
                value = program.slice(source, start, dim * mul)
            else:
                value = program.concatenate(
                    [
                        program.slice(feature, pos + a * width, width)
                        for a in range(dim)
                        for feature, blocks_in in fields
                        for (width, ir_in), (_, _, pos) in blocks_in
                        if ir_in == ir
                    ]
                )
            scale = (
                program.slice(weight, offset, mul)
                if dim == 1
                else program.gather(weight, tuple(range(offset, offset + mul)) * dim)
            )
            outputs.append(program.binary("mul", value, scale))
            offset += mul
        roots = outputs if blocks else (program.concatenate(outputs),)
        return repr(
            (
                tuple(program.nodes),
                tuple((root, i, "edge") for i, root in enumerate(roots)),
            )
        )

    @cached_program
    def output_program(
        self, local_dim, global_dim, packed=False, transverse=False, blocks=False
    ):
        program = Program()
        widths = tuple(
            dim * mul for dim, mul, _ in irrep_layout(self.irreps_out, transverse)
        )
        widths = widths if blocks else (sum(widths),)
        wigner = program.input(len(widths), "edge", local_dim * global_dim)
        scale = program.input(len(widths) + 1, "edge", 1)
        values = [program.input(i, "edge", width) for i, width in enumerate(widths)]
        if packed and 0 < program.size(wigner) < sum(widths):
            # A scalar envelope commutes with inverse rotation.
            wigner = program.binary(
                "mul", wigner, program.gather(scale, (0,) * program.size(wigner))
            )
        else:
            values = [
                program.binary("mul", value, program.gather(scale, (0,) * width))
                for value, width in zip(values, widths)
            ]
        message = program.concatenate(values)
        if transverse:
            return repr((tuple(program.nodes), ((message, 0, "edge"),)))
        output = rotate(
            program,
            self.frames[2],
            message,
            wigner,
            local_dim,
            global_dim,
            inverse=True,
            packed=packed,
            native=self.backend == "cuda",
        )
        roots = (
            program.nodes[output][2]
            if blocks and program.nodes[output][0] == "concat"
            else (output,)
        )
        return repr(
            (
                tuple(program.nodes),
                tuple((root, i, "target") for i, root in enumerate(roots)),
            )
        )

    @cached_program
    def convolution_program(
        self,
        local_dim,
        global_dim,
        packed,
        transverse,
        native=True,
        normalized=False,
        target_slot=0,
    ):
        """Encode radial weighting, the local MLP and node aggregation."""
        if transverse:
            program = Program()
            features = program.input(0, "source", self.input_dim)
            edge = program.input(1, "edge", self.edge_dim)
            radial = program.input(2, "edge", self.weight_numel)
            geometry = program.input(3, "edge", 3)
            node_frame, edge_frame, _ = self.transverse_frames
            local_inputs = [
                node_frame.program(program, features, geometry, native=native)
            ]
            if self.use_target:
                target = program.input(target_slot, "target", self.input_dim)
                local_inputs.append(
                    node_frame.program(program, target, geometry, native=native)
                )
            local_inputs.extend(
                (
                    edge_frame.program(program, edge, geometry, native=native)
                    if edge_frame
                    else edge,
                    radial,
                )
            )
            linears = self.transverse_linears
            values = program.compose(
                self.prepare_program(local_dim, global_dim, packed, True, True),
                local_inputs,
            )
        else:
            nodes, outputs = parse_metadata(
                self.prepare_program(
                    local_dim, global_dim, packed, False, True, target_slot
                )
            )
            program, values = Program(nodes), [root for root, _, _ in outputs]
            linears = self.linears
        # Packed forward and inverse rotations are transposes of one input.
        inverse = program.input(
            3 if packed else 4, "edge", 0 if transverse else local_dim * global_dim
        )
        cutoff = program.input(5, "edge", 1)
        gates = self.transverse_gates if transverse else self.gates
        for layer, description in enumerate(linears):
            ins, outs, paths, biases, _ = description
            weight = program.input(
                6 + layer * 2,
                "shared",
                sum(ins[i][1] * outs[j][1] for i, j, _, _ in paths),
            )
            bias = program.input(7 + layer * 2, "shared", sum(n for _, _, n in biases))
            values = linear_program(
                program, values, weight, bias, description, normalized
            )
            if layer < len(gates):
                values = program.compose(
                    gates[layer],
                    [*values, geometry] if transverse else values,
                )
        message = program.concatenate(values)
        output = program.compose(
            self.output_program(local_dim, global_dim, packed, transverse),
            [message, inverse, cutoff],
        )[0]
        if transverse:
            output = self.transverse_frames[2].program(
                program,
                output,
                geometry,
                inverse=True,
                native=native,
            )
        return repr((tuple(program.nodes), ((output, 0, "target"),)))

    def forward(
        self,
        features,
        edge_features,
        conv_weights,
        edge_index,
        wigner,
        wigner_inv,
        cutoff,
        parameters,
        *,
        vectors=None,
        radial_network=None,
        edge_pairs=None,
        num_nodes=None,
    ):
        """Evaluate the radially weighted local MLP and sum at target nodes.

        Parameters
        ----------
        features : torch.Tensor
            Node features in the selected layout.
        edge_features : torch.Tensor or None
            Optional edge features in the selected layout.
        conv_weights : torch.Tensor or tuple
            Radial coefficients with shape ``(edges, weight_numel)``.
            Each coefficient scales all angular components of one irrep copy.
            With ``radial_network``, its inputs may instead be ``(tensor, kind)``
            partitions with ``kind="edge"``, ``"source"`` or ``"target"``.
        edge_index : torch.Tensor
            Source and target indices with shape ``(2, edges)``.
        wigner, wigner_inv : torch.Tensor or None
            Order-major alignment matrices and their scaled inverses, or
            full degree matrices packed into one row per edge. For packed
            storage, pass wigner_inv=None; the same matrices are transposed
            during the output contraction without a separate allocation.
        cutoff : torch.Tensor
            Edge envelope with shape ``(edges, 1)``.
        parameters : sequence
            Alternating weights and bias tensors for every Linear, in layer
            order. Weights are flat tensors or sequences of instruction
            matrices. Bias tensors are empty for maps without biases.
        vectors : torch.Tensor, optional
            Nonzero directions, shape ``(edges, 3)``. Select transverse
            restriction without alignment; pass None for both Wigner tensors.
            Positive orders use spherical subspaces of width ``2*m+1``.
        radial_network : torch.nn.Module, optional
            Network mapping ``conv_weights`` inputs to radial coefficients.
            ``radial_mode`` selects final-projection or full-network fusion.
        edge_pairs : equivariantx.utils.EdgePairs, optional
            Supply invariant radial inputs per undirected pair. Geometry and messages remain directed.
        num_nodes : int, optional
            Number of output receivers. Targets index this prefix of ``features``;
            sources may index every row, including source-only ghost nodes.
            The default uses all feature rows as receivers.

        Returns
        -------
        torch.Tensor
            Aggregated node features in the selected layout with
            the global output representation declared by ``frame_out``.
        """
        if self.node_layout is not None:
            features = self.node_layout(features)
        if self.edge_layout is not None and edge_features is not None:
            edge_features = self.edge_layout(edge_features)
        if len(parameters) != 2 * len(self.linears):
            raise ValueError("Supply weights and a bias tensor for each Linear.")
        parameters = tuple(
            value
            for index, shapes in enumerate(self.linear_weight_shapes)
            for value in (
                flat_weights(parameters[2 * index], shapes, features),
                parameters[2 * index + 1],
            )
        )
        if edge_pairs is not None:
            from ...ops.common.edge_pairs import reciprocal_weights

            conv_weights, _, radial_network = reciprocal_weights(
                self,
                edge_pairs,
                conv_weights,
                None,
                radial_network,
                edge_index,
                local=True,
                dtype=features.dtype,
            )
        validate_module_precision(
            self,
            (
                features,
                edge_features,
                conv_weights,
                edge_index,
                wigner,
                wigner_inv,
                cutoff,
                parameters,
                vectors,
                radial_network,
            ),
        )
        from ...ops.common.radial import cast_radial

        conv_weights = cast_radial(conv_weights, features.dtype)
        cutoff = cutoff.to(features)
        if edge_features is not None:
            edge_features = edge_features.to(features)
        if vectors is not None and (
            vectors.dtype != features.dtype
            or not self.with_transverse
            or (self.auto_packed and features.is_cuda and not config.TORCH_REFERENCE)
        ):
            wigner = (
                torch_wigner.packed(self.wigner, vectors, "recursive")
                if self.backend == "torch" and config.TORCH_REFERENCE
                else self.wigner.forward_packed(
                    vectors, method="auto" if self.backend == "cuda" else "recursive"
                )
            ).to(features)
            wigner_inv = None
            vectors = None
        if wigner is not None and wigner.ndim == 2:
            wigner_inv = None
        if wigner is not None:
            wigner = wigner.to(features)
        if wigner_inv is not None:
            wigner_inv = wigner_inv.to(features)
        receivers = features.shape[0] if num_nodes is None else num_nodes
        if self.backend == "cuda" and features.is_cuda:
            from ...ops.cuda.o2.uv import convolution as cuda_kernel

            result = cuda_kernel.evaluate(
                self,
                features,
                edge_features,
                conv_weights,
                wigner,
                wigner_inv,
                cutoff,
                parameters,
                edge_index,
                vectors,
                radial_network,
                receivers,
            )
        else:
            result = torch_kernel.evaluate(
                self,
                features,
                edge_features,
                conv_weights,
                wigner,
                wigner_inv,
                cutoff,
                parameters,
                edge_index,
                vectors,
                radial_network,
                receivers,
            )
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )
