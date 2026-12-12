"""Tiled matrix products and fused expressions for convolution programs."""

from collections import Counter
from functools import lru_cache

import torch

from ....utils.metadata import parse_metadata
from ....utils.program import Program, scalar_product
from ..pointwise import activation_vjp
from .edge_codegen import source as expression_source
from .graph import capture_constant
from .runtime import kernels, runtime

TILE_BYTES = 64 << 20
RADIAL_TILE_BYTES = 128 << 20
FRAME_TILE_BYTES = 256 << 20
FRAME_LIVE_BYTES = 3 << 30
PRODUCT_TILE_BYTES = 512 << 20
CONVOLUTION_TILE_BYTES = 384 << 20
CONVOLUTION_TILE_MIN_EDGES = 16384
TILE_SIZE = 131072


def node_projection(nodes, i, dependent):
    op, _, args, data = nodes[i]
    return (
        op == "matmul"
        and data[0] == 1
        and nodes[args[0]][0] == "input"
        and nodes[args[0]][3][1] in ("source", "target")
        and not dependent[args[1]]
    )


def can_inline_matmul(nodes, i, dependent):
    """Whether an edge-wise matrix product can be inlined."""
    op, _, args, data = nodes[i]
    return (
        op == "matmul"
        and data[0] > 1
        and data[1] <= 11
        and all(dependent[j] for j in args)
    )


def can_inline_frame(nodes, i):
    """Fuse indexed rotations while retaining cooperative matrix adjoints."""
    return nodes[i][0] == "frame" and nodes[i][3][1] in (0, 2)


def matrix_input(nodes, i, shape):
    """Keep matrix transposes as BLAS views rather than flattened copies."""
    return (
        nodes[i][2][0]
        if nodes[i][0] == "transpose" and nodes[i][3] == shape[::-1]
        else i
    )


@lru_cache(maxsize=128)
def execution_plan(metadata):
    nodes, outputs = parse_metadata(metadata)
    result = []
    for op, _, args, data in nodes:
        result.append(
            data[1] != "shared" if op == "input" else any(result[i] for i in args)
        )
    # Cache tile intermediates with multiple consumers.
    consumers, live = Counter(root for root, _, _ in outputs), set()

    def visit(i):
        if i not in live:
            live.add(i)
            for j in nodes[i][2]:
                consumers[j] += 1
                visit(j)

    for root, _, _ in outputs:
        visit(root)
    frame_terms = {}
    for i in sorted(live):
        op, _, args, data = nodes[i]
        if op == "frame" and data[1] == 1:
            frame_terms[i] = (i,)
        elif op == "add" and all(j in frame_terms and consumers[j] == 1 for j in args):
            frame_terms[i] = tuple(k for j in args for k in frame_terms[j])
    frame_sums = {i: terms for i, terms in frame_terms.items() if len(terms) > 1}
    indexed_affine = {}
    if any(op == "input" and isinstance(data[1], tuple) for op, _, _, data in nodes):

        def summands(i):
            if nodes[i][0] == "add" and consumers[i] == 1:
                return tuple(k for j in nodes[i][2] for k in summands(j))
            return (i,)

        for i in live:
            if nodes[i][0] != "add":
                continue
            terms = tuple(k for j in nodes[i][2] for k in summands(j))
            matrices = [j for j in terms if nodes[j][0] == "matmul"]
            if len(matrices) != 1:
                continue
            m = matrices[0]
            _, _, (left, right), shape = nodes[m]
            rest = tuple(j for j in terms if j != m)
            if (
                shape[0] == 1
                and result[left]
                and not result[right]
                and any(
                    nodes[j][0] == "input" and isinstance(nodes[j][3][1], tuple)
                    for j in rest
                )
                and all(
                    nodes[j][0] == "input"
                    and nodes[j][1] == shape[2]
                    and (not result[j] or isinstance(nodes[j][3][1], tuple))
                    for j in rest
                )
            ):
                indexed_affine[i] = (m, rest)
    affine = {}
    for i in live:
        op, _, args, _ = nodes[i]
        if op != "add" or consumers[i] <= 1:
            continue
        for matrix, bias in (args, args[::-1]):
            operation, _, operands, shape = nodes[matrix]
            if (
                operation == "matmul"
                and shape[0] == 1
                and consumers[matrix] == 1
                and result[operands[0]]
                and not result[operands[1]]
                and not result[bias]
                and not node_projection(nodes, matrix, result)
            ):
                affine[i] = matrix, bias
                break
    # Reading two or three consumers' cheap pointwise expressions on demand
    # is cheaper than storing another edge tensor between the local GEMMs.
    local_frames = any(nodes[i][0] == "frame" for i in live)
    pointwise = {"add", "mul", "silu", "sigmoid", "tanh", "exp", "activation_vjp"}
    boundaries = (
        frozenset(
            i
            for i in live
            if result[i]
            and consumers[i] > (3 if local_frames and nodes[i][0] in pointwise else 1)
            and (
                nodes[i][0] in pointwise
                or nodes[i][0] in ("product", "scatter")
                or can_inline_matmul(nodes, i, result)
            )
        )
        | frame_sums.keys()
        | affine.keys()
        | indexed_affine.keys()
    )
    expressions, dependencies, uses = {}, {}, Counter()

    def require(kind, i):
        key = kind, i
        uses[key] += 1
        if key in dependencies:
            return
        op, _, args, data = nodes[i]
        if kind == "value":
            if op in ("input", "constant"):
                children = ()
            elif (
                not result[i]
                and op == "mul"
                and (factor := scalar_product(nodes, args)) is not None
            ):
                children = (("value", factor[0]),)
            elif node_projection(nodes, i, result):
                children = (("value", matrix_input(nodes, args[1], data[1:])),)
            elif i in indexed_affine:
                m, _ = indexed_affine[i]
                _, _, (left, right), shape = nodes[m]
                children = tuple(
                    ("value", matrix_input(nodes, j, dims))
                    for j, dims in zip((left, right), (shape[:2], shape[1:]))
                )
            elif i in affine:
                matrix, bias = affine[i]
                _, _, (left, right), shape = nodes[matrix]
                children = (
                    ("value", matrix_input(nodes, left, shape[:2])),
                    ("value", matrix_input(nodes, right, shape[1:])),
                    ("value", bias),
                )
            elif i in frame_sums:
                children = tuple(
                    ("value", j)
                    for term in frame_sums[i]
                    for role, j in enumerate(nodes[term][2])
                    if role != 1
                    and not (
                        role == 0
                        and nodes[j][0] == "input"
                        and nodes[j][3][1] in ("source", "target")
                    )
                )
            elif op == "product":
                output = nodes[i][3][1]
                children = tuple(
                    ("value", j) for role, j in enumerate(args) if role != output
                )
            elif op == "frame" and not can_inline_frame(nodes, i):
                children = tuple(
                    ("value", j)
                    for role, j in enumerate(args)
                    if role != nodes[i][3][1]
                    and not (
                        role == 0
                        and nodes[j][0] == "input"
                        and nodes[j][3][1] in ("source", "target")
                    )
                )
            elif op == "convolution":
                output = nodes[i][3][2]
                children = tuple(
                    ("value", j)
                    for role, j in enumerate(args)
                    if role != output
                    and not (
                        nodes[j][0] == "input"
                        and nodes[j][3][1] in ("source", "target")
                    )
                )
            elif op == "matmul" and not can_inline_matmul(nodes, i, result):
                children = tuple(
                    ("value", matrix_input(nodes, j, dims))
                    for j, dims in zip(args, (data[:2], data[1:]))
                )
            elif (
                not result[i]
                or op == "slice"
                and (args[0] in boundaries or nodes[args[0]][0] == "matmul")
            ):
                children = tuple(("value", j) for j in args)
            else:
                expressions[i] = expression(nodes, i, result, boundaries)
                children = tuple(("value", j) for j in expressions[i][1])
        elif not result[i]:
            children = (("value", i),)
        elif op in ("convolution", "frame"):
            children = (("value", i),)
        elif op == "matmul" and all(result[j] for j in args):
            children = tuple(
                ("value", matrix_input(nodes, j, dims))
                for j, dims in zip(args, (data[:2], data[1:]))
            )
        elif op in (
            "add",
            "slice",
            "unslice",
            "concat",
            "transpose",
            "gather",
            "scatter",
        ):
            children = tuple(("reduce", j) for j in args)
        elif op == "mul" and (factor := scalar_product(nodes, args)) is not None:
            children = (("reduce", factor[0]),)
        elif op in ("mul", "matmul") and any(not result[j] for j in args):
            children = tuple(("reduce" if result[j] else "value", j) for j in args)
        else:
            children = (("value", i),)
        dependencies[key] = children
        for child in children:
            require(*child)

    def accumulate(i):
        op, _, args, _ = nodes[i]
        if op in ("add", "unslice"):
            for j in args:
                accumulate(j)
        else:
            require("reduce", i)

    for root, _, kind in outputs:
        if kind == "shared":
            accumulate(root)
        else:
            require("value", root)
    return (
        nodes,
        outputs,
        tuple(result),
        expressions,
        dependencies,
        affine,
        indexed_affine,
        frame_sums,
        uses,
    )


@lru_cache(maxsize=128)
def uses_matrix_products(metadata):
    """Select tiled execution for contractions and normalization expressions."""
    nodes, outputs = parse_metadata(metadata)
    if any(isinstance(kind, tuple) for _, _, kind in outputs):
        return True
    dependent = []
    for op, _, args, data in nodes:
        dependent.append(
            data[1] != "shared" if op == "input" else any(dependent[j] for j in args)
        )
    return any(
        op == "input"
        and isinstance(data[1], tuple)
        or op
        in ("convolution", "product", "frame", "normalize", "inv_norm", "mean", "rsqrt")
        or op == "matmul"
        and not can_inline_matmul(nodes, i, dependent)
        for i, (op, _, _, data) in enumerate(nodes)
    )


def expression(nodes, root, dependent, boundaries=frozenset()):
    """Separate dense contractions from the surrounding fused operations."""
    program, leaves, translated = Program(), [], {}

    def visit(i):
        if i not in translated:
            op, size, args, data = nodes[i]
            if op == "constant" and i != root:
                translated[i] = program.constant(size, data)
            elif (
                op in ("input", "convolution", "product")
                or op == "frame"
                and not can_inline_frame(nodes, i)
                or op == "matmul"
                and not can_inline_matmul(nodes, i, dependent)
                or not dependent[i]
                or i != root
                and i in boundaries
            ):
                slot = len(leaves)
                leaves.append(i)
                kind = (
                    data[1]
                    if op == "input" and not isinstance(data[1], tuple)
                    else "shared"
                    if not dependent[i]
                    else nodes[args[0]][3][1]
                    if node_projection(nodes, i, dependent)
                    else "edge"
                )
                translated[i] = program.input(slot, kind, size)
            else:
                translated[i] = program.add(
                    op, size, tuple(visit(j) for j in args), data
                )
        return translated[i]

    output = visit(root)
    return repr((tuple(program.nodes), ((output, 0, "edge"),))), tuple(leaves)


@lru_cache(maxsize=1024)
def expression_spec(metadata, dtype):
    nodes, _ = parse_metadata(metadata)
    mode = (
        "row"
        if any(op in ("normalize", "inv_norm", "mean") for op, _, _, _ in nodes)
        else "edge"
        if any(
            op in ("product", "matmul")
            or op == "scatter"
            and max(Counter(data).values(), default=0) > 8
            for op, _, _, data in nodes
        )
        else "pointwise"
    )
    code, storage, slots = expression_source(dtype, metadata, mode, 0, 4, 0.0, 0, 1)
    return code, storage, slots, mode


@lru_cache(maxsize=1024)
def expression_kernel(metadata, dtype, device):
    code, storage, slots, mode = expression_spec(metadata, dtype)
    kernel = kernels([code], device)[code]
    size = storage * (8 if dtype == torch.float64 else 4)
    processors = torch.cuda.get_device_properties(device).multi_processor_count
    return kernel, storage, slots, size, processors, mode


@lru_cache(maxsize=128)
def compile_frame_expressions(metadata, dtype, device):
    """Compile independent wide frame expressions in the live tile schedule."""
    nodes, outputs, _, expressions, *_ = execution_plan(metadata)
    if len(expressions) < 12 or not any(
        op == "frame" and parse_metadata(data[0])[2] >= 2048 for op, _, _, data in nodes
    ):
        return
    roots = {root for root, _, _ in outputs}
    # Output kernels can be replaced by a target reduction or a node GEMM.
    # Only prepare intermediate expressions that the tile itself evaluates.
    sources = {
        expression_spec(part, dtype)[0]
        for i, (part, _) in expressions.items()
        if i not in roots
        and any(
            op == "frame" and parse_metadata(data[0])[2] >= 2048
            for op, _, _, data in parse_metadata(part)[0]
        )
    }
    if sources:
        kernels(sources, device)


@lru_cache(maxsize=128)
def reduces_frames(metadata):
    """Whether an expression contains inverse rotations suitable for CSR reduction."""
    nodes, _ = parse_metadata(metadata)
    return any(op == "frame" and data[1] == 0 for op, _, _, data in nodes) and not any(
        op in ("normalize", "inv_norm", "mean", "scatter", "matmul", "product")
        for op, _, _, _ in nodes
    )


@lru_cache(maxsize=256)
def indices(values, device):
    return torch.tensor(values, dtype=torch.int64, device=device)


def column_indices(values, device):
    """Keep captured index tables alive independently of the eager cache."""
    return capture_constant(indices, values, device)


def transform(op, size, values, data):
    """Evaluate shared expressions and linear maps of reduced adjoints."""
    x = values[0] if values else None
    if op == "add":
        return x + values[1]
    if op == "mul":
        return x * values[1]
    if op == "slice":
        return x[:, data : data + size]
    if op == "unslice":
        return torch.nn.functional.pad(x, (data, size - data - x.shape[1]))
    if op == "concat":
        return torch.cat(values, dim=1)
    if op == "transpose":
        return x.reshape(x.shape[0], *data).transpose(1, 2).reshape(x.shape[0], size)
    if op == "gather":
        return x.index_select(1, column_indices(data, x.device))
    if op == "scatter":
        return x.new_zeros((x.shape[0], size)).index_add_(
            1, column_indices(data, x.device), x
        )
    if op == "matmul":
        rows, inner, columns = data
        a = x.reshape(x.shape[0], rows, inner)
        b = values[1].reshape(values[1].shape[0], inner, columns)
        if b.shape[0] == 1:
            return (a.reshape(a.shape[0] * rows, inner) @ b[0]).reshape(
                a.shape[0], size
            )
        return torch.matmul(a, b).flatten(1)
    if op == "silu":
        return torch.nn.functional.silu(x)
    if op == "activation_vjp":
        return activation_vjp(*values, *data)
    if op == "mean":
        return x.mean(-1, keepdim=True).expand_as(x)
    if op in ("sigmoid", "tanh", "sin", "cos", "exp", "reciprocal", "rsqrt"):
        return getattr(torch, op)(x)
    raise NotImplementedError(op)


class TiledProgram:
    """Evaluate one edge tile, sharing parameter expressions across tiles."""

    def __init__(self, plan, inputs, source, target, begin, end, shared):
        (
            self.nodes,
            _,
            self.dependent,
            self.expressions,
            self.dependencies,
            self.affine,
            self.indexed_affine,
            self.frame_sums,
            uses,
        ) = plan
        self.uses = uses.copy()
        self.inputs = inputs
        self.source, self.target = source[begin:end], target[begin:end]
        self.begin, self.end, self.shared = begin, end, shared
        self.values, self.reductions = {}, {}
        self.destinations = {}
        self.completed = set()
        self.local = None

    def reduce_owners(self, descriptions, destinations):
        """Return the output roots not accumulated by a specialized tile."""
        return descriptions

    def release(self, kind, i):
        """Release a tile intermediate after its last consumer is enqueued."""
        key = kind, i
        self.uses[key] -= 1
        if not self.uses[key]:
            (self.values if kind == "value" else self.reductions).pop(i, None)

    def project_node(self, i):
        """Cache a shared linear map before gathering its node rows."""
        _, _, args, data = self.nodes[i]
        if ("node", i) not in self.shared:
            slot, _ = self.nodes[args[0]][3]
            weight = self.matrix(args[1], data[1], data[2])[0]
            self.shared["node", i] = self.inputs[slot].flatten(1) @ weight
        return self.shared["node", i]

    def value(self, i, destination=None):
        cache = self.values if self.dependent[i] else self.shared
        if i not in cache:
            op, size, args, data = self.nodes[i]
            if op == "input":
                slot, kind = data
                x = (
                    self.inputs[slot].reshape(1, -1)
                    if kind == "shared"
                    else self.inputs[slot].flatten(1)
                )
                if kind == "edge":
                    x = x[self.begin : self.end]
                elif isinstance(kind, tuple):
                    x = x.index_select(0, self.inputs[kind[1]][self.begin : self.end])
                elif kind in ("source", "target"):
                    x = x.index_select(
                        0, self.source if kind == "source" else self.target
                    )
            elif op == "constant":
                x = self.inputs[0].new_full((1, size), data)
            elif (
                not self.dependent[i]
                and op == "mul"
                and (factor := scalar_product(self.nodes, args)) is not None
            ):
                x = self.value(factor[0]) * factor[1]
            elif node_projection(self.nodes, i, self.dependent):
                _, kind = self.nodes[args[0]][3]
                x = self.project_node(i).index_select(
                    0, self.source if kind == "source" else self.target
                )
            elif i in self.indexed_affine:
                from .layout import gather_sum

                m, terms = self.indexed_affine[i]
                _, _, (left, right), (_, inner, width) = self.nodes[m]
                rows = self.end - self.begin
                tables, indices = [], []
                for j in terms:
                    slot, kind = self.nodes[j][3]
                    if kind == "shared":
                        tables.append(
                            self.inputs[slot].reshape(1, width).expand(rows, -1)
                        )
                        indices.append(None)
                    else:
                        tables.append(self.inputs[slot])
                        indices.append(self.inputs[kind[1]][self.begin : self.end])
                x = gather_sum(tables, indices)
                x.addmm_(
                    self.matrix(left, 1, inner).reshape(rows, inner),
                    self.matrix(right, inner, width)[0],
                )
            elif i in self.affine:
                matrix, bias = self.affine[i]
                _, _, (left, right), (_, inner, columns) = self.nodes[matrix]
                a = self.matrix(left, 1, inner).reshape(-1, inner)
                b = self.matrix(right, inner, columns)[0]
                x = torch.addmm(self.value(bias).reshape(-1), a, b, out=destination)
            elif op == "convolution":
                # Edge-local adjoints can accumulate directly into their sole
                # output. Node and shared adjoints have different reductions.
                role = data[2]
                if destination is not None and role not in (
                    0,
                    2,
                    4 if data[0] == "o3" else 6,
                ):
                    x = self.convolution(i, destination.zero_())
                else:
                    x = self.convolution(i)
            elif i in self.frame_sums:
                x = self.frame_sum(i)
            elif op == "frame" and not can_inline_frame(self.nodes, i):
                x = self.frame(i)
            elif op == "product":
                from .channel_product import channel_product

                metadata, role, required = data
                # The first operand supplies the tile size. The ignored output
                # role is empty, so shared inputs do not reduce the output rows.
                rows = self.end - self.begin if self.dependent[i] else 1
                operands = [self.inputs[0].new_empty((rows, 0))]
                operands.extend(
                    self.inputs[0].new_empty((0, self.nodes[j][1]))
                    if k == role
                    else self.value(j)
                    for k, j in enumerate(args)
                )
                terms = ((tuple(range(1, len(operands))), role, 0, required),)
                x = channel_product(repr(metadata), repr(terms), operands)[0]
            elif op in ("normalize", "inv_norm") and not self.dependent[i]:
                key = ("normalization", args[0], data)
                if key not in self.values:
                    value = self.value(args[0])
                    if data[1]:
                        normal, _, inverse = torch.native_layer_norm(
                            value, (size,), None, None, data[0]
                        )
                    else:
                        inverse = (
                            value.square().mean(-1, keepdim=True) + data[0]
                        ).rsqrt()
                        normal = value * inverse
                    self.values[key] = normal, inverse.expand_as(value)
                x = self.values[key][op == "inv_norm"]
            elif op == "matmul" and not can_inline_matmul(
                self.nodes, i, self.dependent
            ):
                rows, inner, columns = data
                a = self.matrix(args[0], rows, inner)
                b = self.matrix(args[1], inner, columns)
                if destination is not None and self.dependent[i]:
                    x = destination
                    if b.shape[0] == 1:
                        torch.mm(
                            a.reshape(a.shape[0] * rows, inner),
                            b[0],
                            out=x.view(x.shape[0] * rows, columns),
                        )
                    else:
                        torch.matmul(a, b, out=x.view(x.shape[0], rows, columns))
                elif b.shape[0] == 1:
                    x = (a.reshape(a.shape[0] * rows, inner) @ b[0]).reshape(
                        a.shape[0], size
                    )
                else:
                    x = torch.matmul(a, b).flatten(1)
            elif not self.dependent[i] or op == "slice" and i not in self.expressions:
                x = transform(op, size, [self.value(j) for j in args], data)
            else:
                metadata, values = self.expression_inputs(i)
                x = (
                    destination
                    if destination is not None
                    else self.inputs[0].new_empty((self.end - self.begin, size))
                )
                kernel, storage, slots, nbytes, processors, mode = expression_kernel(
                    metadata, x.dtype, x.device
                )
                shared = nbytes <= 49152
                blocks = x.shape[0] if shared else min(x.shape[0], 2 * processors)
                if mode == "pointwise":
                    blocks = min((x.numel() + 255) // 256, 16 * processors)
                elif mode == "row":
                    blocks = (x.shape[0] + 3) // 4
                workspace = None if shared else x.new_empty((blocks, storage))
                args = [v.data_ptr() for v in values[:slots]]
                args += [
                    self.source.data_ptr(),
                    self.target.data_ptr(),
                    0,
                    0,
                    0 if workspace is None else workspace.data_ptr(),
                    x.data_ptr(),
                    x.shape[0],
                ]
                runtime().launch(
                    [
                        (
                            kernel,
                            args,
                            blocks,
                            1,
                            256 if mode == "pointwise" or storage >= 8192 else 128,
                            nbytes if shared else 0,
                        )
                    ],
                    torch.cuda.current_stream(x.device).cuda_stream,
                )
            cache[i] = x
            if op != "convolution":
                for child in self.dependencies["value", i]:
                    self.release(*child)
        return cache[i]

    def matrix(self, i, rows, columns):
        """Return a batched matrix, retaining a transposed input's strides."""
        op, _, args, data = self.nodes[i]
        if op == "transpose" and data == (columns, rows):
            value = self.value(args[0])
            return value.reshape(value.shape[0], *data).transpose(1, 2)
        value = self.value(i)
        return value.reshape(value.shape[0], rows, columns)

    def expression_inputs(self, i):
        """Resolve expression leaves without expanding indexed node arrays."""
        if i not in self.expressions:
            self.expressions[i] = expression(self.nodes, i, self.dependent)
        metadata, leaves = self.expressions[i]
        values = [
            (
                self.inputs[self.nodes[j][3][0]]
                if self.nodes[j][0] == "input"
                and self.nodes[j][3][1] in ("source", "target")
                else self.project_node(j)
                if node_projection(self.nodes, j, self.dependent)
                else self.value(j)
            ).contiguous()
            for j in leaves
        ]
        return metadata, values

    def reduce_expression(self, i, output, kind):
        """Consume local expressions directly in a CSR node reduction."""
        from .edge_codegen import launch

        metadata, values = self.expression_inputs(i)
        nodes, descriptions = parse_metadata(metadata)
        metadata = repr((nodes, ((descriptions[0][0], 0, kind),)))
        launch(metadata, values, self.source, self.target, [output], mode="node")
        for child in self.dependencies["value", i]:
            self.release(*child)

    def frame(self, i, destination=None, destination_index=None):
        """Run the frame and its adjoints without saving full-edge rotations."""
        from .frame import contract

        _, _, args, (layout, role) = self.nodes[i]
        rows = self.end - self.begin
        index, count = self.source, rows
        values = []
        for k, j in enumerate(args):
            op, _, _, data = self.nodes[j]
            if k == role:
                value = self.inputs[0].new_empty((rows, 0))
            elif k == 0 and op == "input" and data[1] in ("source", "target"):
                value = self.inputs[data[0]].flatten(1)
                index = self.source if data[1] == "source" else self.target
                count = value.shape[0]
            else:
                value = self.value(j).expand(rows, -1)
                if k == 0:
                    if self.local is None:
                        self.local = torch.arange(rows, device=self.source.device)
                    index = self.local
            values.append(value)
        if destination is not None:
            index, count = destination_index, destination.shape[0]
        return contract(
            *values,
            index,
            count,
            layout,
            role,
            rowwise=role == 0 and destination is None,
            output=destination,
        )

    def frame_sum(self, i):
        """Accumulate shared rotation adjoints before writing an edge array."""
        from .frame import matrix_sum

        layouts, operands = [], []
        for term in self.frame_sums[i]:
            _, _, args, (layout, _) = self.nodes[term]
            op, _, _, data = self.nodes[args[0]]
            if op == "input" and data[1] in ("source", "target"):
                nodes = self.inputs[data[0]].flatten(1)
                index = self.source if data[1] == "source" else self.target
            else:
                nodes = self.value(args[0]).expand(self.end - self.begin, -1)
                if self.local is None:
                    self.local = torch.arange(nodes.shape[0], device=nodes.device)
                index = self.local
            layouts.append(layout)
            edges = self.value(args[2]).expand(self.end - self.begin, -1)
            operands.append((nodes, edges, index))
        return matrix_sum(tuple(layouts), operands)

    def convolution(self, i, destination=None):
        """Dispatch a tensor-product tile without gathering node features."""
        if i in self.values:
            return self.values[i]
        _, _, args, data = self.nodes[i]
        kind, metadata, _, weighted, _, order = data
        siblings = [
            j
            for j, (op, _, other, spec) in enumerate(self.nodes)
            if op == "convolution"
            and (j == i or order <= 1)
            and ("value", j) in self.dependencies
            and j not in self.completed
            and spec[:2] == data[:2]
            and spec[3:] == data[3:]
            and other == args
            and (
                spec[2] not in (0, 4 if kind == "o3" else 6)
                or j in self.destinations
                or j == i
            )
        ]
        groups, results = {}, []
        for j in siblings:
            source, target, values, result = self.convolution_operands(
                j, self.destinations.get(j, destination if j == i else None)
            )
            role = self.nodes[j][3][2]
            key = source.data_ptr(), target.data_ptr()
            if key not in groups:
                groups[key] = (source, target, [], values, [])
            _, _, roles, operands, outputs = groups[key]
            # Each VJP ignores its own operand. Other VJPs supply that operand,
            # allowing all requested derivatives to share one contraction.
            for k, value in enumerate(values):
                if k != role:
                    operands[k] = value
            roles.append(role)
            outputs.append(result)
            results.append(result.reshape(1, -1) if role == 2 else result)
        for source, target, roles, operands, outputs in groups.values():
            if kind == "o3":
                from .o3.convolution import contract

                program = (
                    (
                        tuple(range(len(operands))),
                        weighted,
                        tuple(zip(roles, range(len(roles)))),
                    ),
                )
                contract(metadata, program, source, target, operands, outputs)
            else:
                from ....utils.metadata import kernel_plan
                from .o2_o3.convolution import contract_many

                contract_many(
                    kernel_plan(metadata),
                    source,
                    target,
                    [(tuple(roles), tuple(operands), tuple(outputs), weighted)],
                )
        for j, result in zip(siblings, results):
            self.values[j] = result
            self.completed.add(j)
            for child in self.dependencies["value", j]:
                self.release(*child)
        return self.values[i]

    def convolution_operands(self, i, destination):
        """Prepare a tile's operands and the requested reduction destination."""
        _, size, args, (kind, metadata, role, weighted, shape, _) = self.nodes[i]
        output_role = 4 if kind == "o3" else 6
        source, target = self.source, self.target
        rows = self.end - self.begin
        values = []
        for k, j in enumerate(args):
            if k == role:
                if k == 2:
                    value = (
                        self.inputs[0].new_zeros(shape)
                        if destination is None
                        else destination.reshape(shape)
                    )
                elif destination is not None:
                    value = destination
                    op, _, _, storage = self.nodes[j]
                    if op == "input" and storage[1] in ("source", "target"):
                        index = self.source if storage[1] == "source" else self.target
                        if k == 0:
                            source = index
                        elif k == output_role:
                            target = index
                else:
                    value = self.inputs[0].new_zeros((rows, size))
                    if k in (0, output_role):
                        if self.local is None:
                            self.local = torch.arange(rows, device=source.device)
                        if k == 0:
                            source = self.local
                        else:
                            target = self.local
                values.append(value)
                continue
            op, width, _, data = self.nodes[j]
            if op == "input" and data[1] in ("source", "target"):
                value = self.inputs[data[0]].flatten(1)
                if k == 0:
                    source = self.source if data[1] == "source" else self.target
                elif k == output_role:
                    target = self.source if data[1] == "source" else self.target
            else:
                value = self.value(j)
                if k not in (0, 2, output_role) and not self.dependent[j]:
                    # Keep adjoints edge-wise until the expression program
                    # reduces them, including broadcast radial inputs.
                    value = value.expand(rows, -1).contiguous()
                if k == 0:
                    value = value.expand(rows, -1).contiguous()
                    if self.local is None:
                        self.local = torch.arange(rows, device=source.device)
                    source = self.local
                elif k == output_role:
                    value = value.expand(rows, -1).contiguous()
                    if self.local is None:
                        self.local = torch.arange(rows, device=source.device)
                    target = self.local
            if k == 2:
                cache = self.values if self.dependent[j] else self.shared
                key = ("projection", j, shape)
                if key not in cache:
                    cache[key] = value.reshape(shape)
                value = cache[key]
            values.append(value.contiguous())
        # A contraction never reads its own output role. Its zero-initialized
        # accumulator supplies the shape without a second full-size operand.
        return source, target, values, values[role]

    def reduce(self, i):
        """Sum parameter adjoints before allocating per-edge outer products."""
        if i not in self.reductions:
            op, size, args, data = self.nodes[i]
            if not self.dependent[i]:
                x = self.value(i) * (self.end - self.begin)
            elif op == "convolution":
                # The contraction already reduces shared projection adjoints.
                x = self.value(i)
                if data[2] != 2:
                    x = x.sum(0, keepdim=True)
            elif op == "matmul" and all(self.dependent[j] for j in args):
                rows, inner, columns = data
                a = self.matrix(args[0], rows, inner)
                b = self.matrix(args[1], inner, columns)
                x = (
                    a.transpose(1, 2).reshape(a.shape[0] * inner, rows).T
                    @ b.reshape(b.shape[0] * inner, columns)
                ).reshape(1, size)
            elif op in (
                "add",
                "slice",
                "unslice",
                "concat",
                "transpose",
                "gather",
                "scatter",
            ):
                x = transform(op, size, [self.reduce(j) for j in args], data)
            elif (
                op == "mul" and (factor := scalar_product(self.nodes, args)) is not None
            ):
                x = self.reduce(factor[0]) * factor[1]
            elif op in ("mul", "matmul") and any(not self.dependent[j] for j in args):
                x = transform(
                    op,
                    size,
                    [
                        self.reduce(j) if self.dependent[j] else self.value(j)
                        for j in args
                    ],
                    data,
                )
            else:
                x = self.value(i).sum(0, keepdim=True)
            self.reductions[i] = x
            for child in self.dependencies["reduce", i]:
                self.release(*child)
        return self.reductions[i]

    def accumulate(self, i, output):
        """Write parameter slices without padding each path to the full matrix."""
        op, _, args, data = self.nodes[i]
        if op == "add":
            for j in args:
                self.accumulate(j, output)
        elif op == "unslice":
            self.accumulate(args[0], output[:, data : data + self.nodes[args[0]][1]])
        else:
            matrix = args[0] if op == "transpose" else i
            name, _, operands, shape = self.nodes[matrix]
            if (
                name == "matmul"
                and (op != "transpose" or data == (shape[0], shape[2]))
                and all(self.dependent[j] for j in operands)
                and self.uses["reduce", i] == 1
                and i not in self.reductions
                and self.uses["reduce", matrix] == 1
                and matrix not in self.reductions
            ):
                # Direct GEMM accumulation into the parameter gradient, also
                # when nn.Linear stores its weight in the transposed layout.
                rows, inner, columns = shape
                left = self.matrix(operands[0], rows, inner)
                right = self.matrix(operands[1], inner, columns)
                destination = (
                    output.view(columns, rows).T
                    if op == "transpose"
                    else output.view(rows, columns)
                )
                destination.addmm_(
                    left.transpose(1, 2).reshape(-1, rows).T,
                    right.reshape(-1, columns),
                )
                for child in self.dependencies["reduce", matrix]:
                    self.release(*child)
                if matrix != i:
                    self.release("reduce", matrix)
            else:
                output.add_(self.reduce(i))
            self.release("reduce", i)


@lru_cache(maxsize=128)
def tile_width(metadata):
    """Estimate peak per-row storage using the tile's evaluation/release order."""
    nodes, outputs, dependent, expressions, dependencies, _, _, _, counts = (
        execution_plan(metadata)
    )
    uses, values, references = counts.copy(), {}, Counter()
    resident = peak = 0
    destinations = {root for root, _, kind in outputs if kind in ("source", "target")}

    def release(key):
        nonlocal resident
        uses[key] -= 1
        if not uses[key]:
            owner = values.pop(key, None)
            if owner is not None:
                references[owner] -= 1
                if not references[owner]:
                    resident -= nodes[owner][1]

    def evaluate(key):
        nonlocal resident, peak
        if key in values:
            return
        kind, i = key
        op, _, args, data = nodes[i]
        for child in dependencies[key]:
            j = child[1]
            if (
                kind == "value"
                and i in expressions
                and (
                    nodes[j][0] == "input"
                    and nodes[j][3][1] in ("source", "target")
                    or node_projection(nodes, j, dependent)
                )
            ):
                # Fused expressions gather these directly, without a tile copy.
                continue
            evaluate(child)
        owner = None
        if kind == "value" and dependent[i]:
            if op == "slice" and i not in expressions:
                # A slice keeps its parent's allocation alive after release.
                owner = values[dependencies[key][0]]
            elif not (
                op == "input"
                and data[1] == "edge"
                or op == "convolution"
                and (data[2] == 2 or i in destinations)
            ):
                owner = i
        values[key] = owner
        if owner is not None:
            if not references[owner]:
                resident += nodes[owner][1]
            references[owner] += 1
        # Shared matrix adjoints are reduced by GEMM, not materialized per row.
        # Its transposed left operand may need a temporary packed tile.
        temporary = (
            nodes[args[0]][1]
            if kind == "reduce"
            and op == "matmul"
            and all(dependent[j] for j in args)
            and data[0] > 1
            else 0
        )
        peak = max(peak, resident + temporary)
        for child in dependencies[key]:
            release(child)

    def accumulate(i):
        op, _, args, _ = nodes[i]
        if op in ("add", "unslice"):
            for j in args:
                accumulate(j)
        else:
            evaluate(("reduce", i))
            release(("reduce", i))

    for root, _, kind in outputs:
        if kind == "shared":
            accumulate(root)
            continue
        op, _, args, data = nodes[root]
        key = "value", root
        if (
            kind in ("source", "target")
            and op == "matmul"
            and data[0] == 1
            and not dependent[args[1]]
            and not node_projection(nodes, root, dependent)
            and counts[key] == 1
        ):
            # This map runs after node reduction, outside the tile workspace.
            for child in dependencies[key]:
                evaluate(child)
            for child in dependencies[key]:
                release(child)
        else:
            evaluate(key)
        release(key)
    return max(128, peak)


@lru_cache(maxsize=256)
def launch_layout(metadata):
    plan = execution_plan(metadata)
    writes = Counter(slot for _, slot, _ in plan[1])
    shared = frozenset(slot for _, slot, kind in plan[1] if kind == "shared")
    return tuple(sorted(writes)), shared, writes


@lru_cache(maxsize=256)
def tile_rows(metadata, element_size, workspace):
    """Select a GEMM batch size using fixed program widths."""
    plan = execution_plan(metadata)
    node_product = any(op == "product" for op, _, _, _ in plan[0]) and not any(
        op == "convolution" or op == "input" and data[1] in ("source", "target")
        for op, _, _, data in plan[0]
    )
    width = (
        tile_width(metadata)
        if node_product
        else max(
            (max(data[1:]) for op, _, _, data in plan[0] if op == "matmul"),
            default=128,
        )
    )
    # The mixed adjoint of an ordinary radial MLP keeps several wide rows
    # live at once. Bound their sum, not just the widest GEMM operand.
    radial = (
        not node_product
        and any(
            op in ("silu", "sigmoid", "tanh", "activation_vjp") for op, *_ in plan[0]
        )
        and any(op == "matmul" for op, *_ in plan[0])
        and not any(
            op in ("convolution", "frame", "product")
            or (op == "input" and data[1] not in ("edge", "shared"))
            for op, _, _, data in plan[0]
        )
    )
    if radial:
        width = max(width, tile_width(metadata))
    channel_frame = any(op == "frame" for op, _, _, _ in plan[0]) and any(
        op == "matmul" and data[0] > 1 and not plan[2][args[1]]
        for op, _, args, data in plan[0]
    )
    budget = (
        PRODUCT_TILE_BYTES
        if node_product
        else FRAME_TILE_BYTES
        if channel_frame
        else RADIAL_TILE_BYTES
        if radial
        else TILE_BYTES
    )
    rows = min(TILE_SIZE, budget // (max(1, width) * element_size))
    if channel_frame and not workspace:
        # A mixed force/parameter derivative can keep several rotated feature
        # blocks live even when the graph fits in a single ordinary edge tile.
        workspace = FRAME_LIVE_BYTES
    if (
        workspace
        and not node_product
        and any(op in ("frame", "convolution") for op, *_ in plan[0])
    ):
        rows = min(rows, workspace // (tile_width(metadata) * element_size))
    return max(256, rows // 128 * 128)


def launch(
    metadata, inputs, source, target, outputs, tile_size=None, *, tile_class=None
):
    """Evaluate a program with bounded intermediate edge storage."""
    plan = execution_plan(metadata)
    if source.numel():
        compile_frame_expressions(metadata, inputs[0].dtype, inputs[0].device)
    if tile_size is None:
        workspace = (
            CONVOLUTION_TILE_BYTES if source.numel() > CONVOLUTION_TILE_MIN_EDGES else 0
        )
        tile_size = tile_rows(metadata, inputs[0].element_size(), workspace)
    descriptions = plan[1]
    slots, shared_slots, writes = launch_layout(metadata)
    destinations = {
        slot: output.reshape(1, -1) if slot in shared_slots else output.flatten(1)
        for slot, output in zip(slots, outputs)
    }
    shared, node_adjoints = {}, {}
    if tile_class is None:
        tile_class = TiledProgram
    for begin in range(0, source.numel(), tile_size):
        end = min(begin + tile_size, source.numel())
        tile = tile_class(plan, inputs, source, target, begin, end, shared)
        tile.destinations = {
            root: destinations[slot]
            for root, slot, kind in descriptions
            if kind in ("source", "target") and tile.nodes[root][0] == "convolution"
        }
        for root, slot, kind in tile.reduce_owners(descriptions, destinations):
            output = destinations[slot]
            if kind == "shared":
                tile.accumulate(root, output)
            elif isinstance(kind, tuple):
                output.index_add_(0, inputs[kind[1]][begin:end], tile.value(root))
                tile.release("value", root)
            elif kind == "edge":
                if writes[slot] == 1:
                    destination = output[begin:end]
                    value = tile.value(root, destination)
                    if value is not destination:
                        destination.copy_(value)
                    del value
                else:
                    output[begin:end].add_(tile.value(root))
                tile.release("value", root)
            else:
                op, _, args, data = tile.nodes[root]
                if (
                    op == "matmul"
                    and data[0] == 1
                    and not tile.dependent[args[1]]
                    and not node_projection(tile.nodes, root, tile.dependent)
                    and plan[-1]["value", root] == 1
                ):
                    # Sum the narrow adjoint at nodes before the shared linear
                    # map, instead of expanding it on every incident edge.
                    key = root, slot, kind
                    if key not in node_adjoints:
                        node_adjoints[key] = (
                            output.new_zeros((output.shape[0], data[1])),
                            tile.matrix(args[1], data[1], data[2])[0],
                        )
                    node_adjoints[key][0].index_add_(
                        0,
                        tile.source if kind == "source" else tile.target,
                        tile.matrix(args[0], 1, data[1]).reshape(-1, data[1]),
                    )
                    for child in tile.dependencies["value", root]:
                        tile.release(*child)
                elif op == "convolution":
                    tile.convolution(root, output)
                elif (
                    root in tile.expressions
                    and reduces_frames(tile.expressions[root][0])
                    and plan[-1]["value", root] == 1
                    and end - begin >= output.shape[0]
                ):
                    # Sparse tiles avoid scanning the entire node output.
                    tile.reduce_expression(root, output, kind)
                else:
                    output.index_add_(
                        0,
                        tile.source if kind == "source" else tile.target,
                        tile.value(root),
                    )
                tile.release("value", root)
    for (_, slot, _), (adjoint, weight) in node_adjoints.items():
        destinations[slot].addmm_(adjoint, weight)
