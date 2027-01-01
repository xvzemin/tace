################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Packed feature views and shared adjoints for TECE-RRA."""

from functools import lru_cache, partial
from math import prod

import torch

from equivariantx.ops.common.channel_product import channel_product
from equivariantx.ops.common.cuda.execution import TiledProgram
from equivariantx.ops.common.cuda.pointwise import real_source
from equivariantx.ops.common.cuda.runtime import kernels, runtime
from equivariantx.utils.frame_program import rotate
from equivariantx.utils.metadata import compact_metadata, parse_metadata
from equivariantx.utils.program import Program

from .expressions import packed_layout, paired_features
from .score import projection_weights, score_roles, tile_score, use_node_projection

ORDER_ROWS = (5, 8, 6, 4, 2)
ORDER_WIDTHS = tuple(n * 128 for n in ORDER_ROWS)
ORDER_PULLBACK = "frozen_order_pullback"
MIN_ORDER_EDGES = 4096


class LocalSplit(torch.autograd.Function):
    """Return packed views with a single shared gradient buffer."""

    @staticmethod
    def forward(ctx, features, ranges, metadata):
        ctx.kernel_metadata = metadata
        ctx.set_materialize_grads(False)
        return tuple(features.narrow(1, start, size) for start, size in ranges)

    @staticmethod
    def backward(ctx, *gradients):
        reference = next((g for g in gradients if g is not None), None)
        if reference is None:
            return None, None, None
        empty = reference.new_empty((reference.shape[0], 0))
        operands = [empty] + [g if g is not None else empty for g in gradients]
        mapping = tuple(range(len(operands)))
        program = tuple(
            (mapping, 0, 0, 1 << (i + 1))
            for i, g in enumerate(gradients)
            if g is not None
        )
        return (
            channel_product(ctx.kernel_metadata, repr(program), operands)[0],
            None,
            None,
        )


@lru_cache(maxsize=1)
def local_orders():
    """Return spherical row and radial group for each local component."""
    radial = [(m, l) for m in range(5) for l in range(m, 5)]
    return tuple(
        (l, l + sign * m, radial.index((m, l)))
        for m in range(5)
        for sign in ((1, -1) if m else (1,))
        for l in range(m, 5)
    )


@lru_cache(maxsize=32)
def paired_layout(nodes):
    """Identify an exact 64-channel endpoint rotation and its radial products."""
    program = Program(nodes)
    source, target, matrix = (
        program.input(0, "source", 1600),
        program.input(0, "target", 1600),
        program.input(5, "edge", 165),
    )
    if max(source, target, matrix) >= len(nodes):
        return None
    features = paired_features(program, source, target, 25, 64)
    pair = rotate(
        program, packed_layout(5, 4, 128), features, matrix, 25, 25, packed=True
    )
    if pair >= len(nodes):
        return None
    paths = tuple(
        ((i, group, i), 1.0) for i, (_, _, group) in enumerate(local_orders())
    )
    radial = (128, (25, 15, 25), paths)
    roles = {
        i: data[1]
        for i, (op, _, args, data) in enumerate(nodes)
        if op == "product" and len(args) == 3 and data[0] == radial
    }
    degrees = tuple(
        program.matmul(
            program.slice(matrix, l * (4 * l**2 - 1) // 3, d * d),
            program.slice(features, l * l * 128, d * 128),
            d,
            d,
            128,
        )
        for l in range(1, 5)
        for d in (2 * l + 1,)
    )
    return (
        pair,
        roles,
        degrees,
        (matrix, source, target),
        projection_weights(program, pair),
    )


def order_slices(nodes, layout):
    """Return the five slices of a weighted endpoint rotation, if present."""
    if layout is not None:
        pair, roles = layout[:2]
        offsets = tuple((sum(ORDER_WIDTHS[:m]), n) for m, n in enumerate(ORDER_WIDTHS))
        for root, role in roles.items():
            if role != 2 or nodes[root][2][0] != pair:
                continue
            slices = sorted(
                (off, size, i)
                for i, (op, size, args, off) in enumerate(nodes)
                if op == "slice" and args == (root,)
            )
            if tuple((off, n) for off, n, _ in slices) == offsets:
                return root, pair, tuple(i for _, _, i in slices)
    return ()


@lru_cache(maxsize=32)
def lower_order_pullback(metadata):
    """Fuse both radial-product adjoints of the frozen five-order rotation."""
    from .frame import ATTENTION_SEEDS

    nodes, roots = parse_metadata(metadata)
    if not any(
        op == "product" and d[0][2][:1] == (ATTENTION_SEEDS,) for op, _, _, d in nodes
    ):
        return metadata
    layout = paired_layout(nodes)
    if layout is None:
        return metadata
    pair, roles, _, (matrix, source, target), _ = layout
    adjoints = sorted((role, i) for i, role in roles.items() if role != 2)
    if [role for role, _ in adjoints] != [0, 1]:
        return metadata
    a, b = (nodes[i][2] for _, i in adjoints)
    weight, grad = a[1:]
    op, _, bands, _ = nodes[grad]
    if (
        b[0] != pair
        or b[2] != grad
        or op != "concat"
        or tuple(nodes[j][1] for j in bands) != ORDER_WIDTHS
    ):
        return metadata
    op, _, terms, _ = nodes[bands[0]]
    if op != "add" or tuple(nodes[j][1] for j in terms) != (640, 640):
        return metadata
    inputs = (source, target, matrix, weight, *terms, *bands[1:])
    if max(inputs) >= min(i for _, i in adjoints):
        return metadata
    widths = tuple(nodes[j][1] for j in inputs)
    rows = list(nodes)
    for role, i in adjoints:
        width = nodes[i][1]
        tag = (1, (*widths, width), (ORDER_PULLBACK, role))
        rows[i] = "product", width, (*inputs, nodes[i][2][role]), (tag, len(inputs), 0)
    return compact_metadata(repr((tuple(rows), roots)))


@lru_cache(maxsize=5)
def paired_source(mode):
    order = local_orders()
    by_degree = mode == "degree"
    cases = []
    for l in range(int(by_degree), 5):
        dim = 2 * l + 1
        offset = l * (4 * l * l - 1) // 3
        lines = [f"Real v{k}=x[(node*25+{l * l + k})*64+c];" for k in range(dim)]
        rows = ((l, row, 0) for row in range(dim)) if by_degree else order
        for a, (degree, row, group) in enumerate(rows):
            if degree != l:
                continue
            if by_degree:
                dot = "Real(0)"
                for k in range(dim):
                    dot = f"fma(d[e*165+{offset + row * dim + k}],v{k},{dot})"
                lines.append(f"out{l}[(e*{dim}+{row})*128+t]={dot};")
                continue
            dot = "+".join(
                f"d[e*165+{offset + row * dim + k}]*v{k}" for k in range(dim)
            )
            m = abs(row - l)
            local = f"(e*{ORDER_ROWS[m]}+{a - sum(ORDER_ROWS[:m])})*128+t"
            packed = f"(e*25+{a})*128+t"
            radial = f"(e*15+{group})*128+t"
            if mode == "pullback":
                grad = f"gh[{local}]+g0[{local}]" if not m else f"g{m}[{local}]"
                lines.extend(
                    (
                        f"Real dy{a}={grad},x{a}=({dot});",
                        f"out[{packed}]=w[{radial}]*dy{a};",
                    )
                )
            elif mode == "orders":
                lines.append(f"out{m}[{local}]=({dot})*w[{radial}];")
            else:
                weight = f"*w[{radial}]" if mode == "weighted" else ""
                lines.append(f"out[{packed}]=({dot}){weight};")
        if mode == "pullback":
            for m in range(l + 1):
                ids = [
                    i for i, (d, k, _) in enumerate(order) if d == l and abs(k - l) == m
                ]
                group = order[ids[0]][2]
                dot = "+".join(f"x{i}*dy{i}" for i in ids)
                lines.append(f"dw[(e*15+{group})*128+t]={dot};")
        cases.append(f"case {l - int(by_degree)}:{{{''.join(lines)}break;}}")
    if mode == "pullback":
        outputs = (
            "const Real* w,const Real* gh,"
            + ",".join(f"const Real* g{m}" for m in range(5))
            + ",Real* out,Real* dw"
        )
    elif mode == "orders":
        outputs = ",".join(f"Real* out{m}" for m in range(5)) + ",const Real* w"
    elif by_degree:
        outputs = ",".join(f"Real* out{l}" for l in range(1, 5))
    else:
        outputs = "Real* out,const Real* w"
    return f"""
    extern "C" __global__ void run(const Real* x,const Real* d,
        const long long* src,const long long* dst,{outputs}) {{
        long long e=blockIdx.x; int t=threadIdx.x, c=t%64;
        long long node=t<64?src[e]:dst[e];
        switch(blockIdx.y){{{"".join(cases)}}}
    }}"""


def order_frames(features, frame, source, target, weight, gradients=()):
    """Write contiguous order blocks or their joint radial-product pullback."""
    rows = source.numel()
    widths = (1920, ORDER_WIDTHS[0], *ORDER_WIDTHS) if gradients else (1920,)
    values = (weight, *gradients)
    if (
        not features.is_cuda
        or features.dtype not in (torch.float32, torch.float64)
        or prod(features.shape[1:]) != 1600
        or (rows and not features.shape[0])
        or source.shape != (rows,)
        or target.shape != source.shape
        or source.dtype != torch.int64
        or target.dtype != source.dtype
        or frame.shape[0:1] != (rows,)
        or prod(frame.shape[1:]) != 165
        or frame.dtype != features.dtype
        or any(v.device != features.device for v in (source, target, frame))
        or len(values) != len(widths)
        or any(
            v.dtype != features.dtype
            or v.device != features.device
            or v.ndim != 2
            or v.shape[1] != n
            or v.shape[0] not in (1, rows)
            for v, n in zip(values, widths, strict=True)
        )
    ):
        raise ValueError("Invalid operands for the frozen FP32/FP64 order blocks.")
    sizes = (3200, 1920) if gradients else ORDER_WIDTHS
    out = tuple(features.new_empty((rows, width)) for width in sizes)
    if rows:
        inputs = tuple(v.expand(rows, -1).contiguous() for v in values)
        operands = (*inputs, *out) if gradients else (*out, *inputs)
        code = paired_source("pullback" if gradients else "orders")
        args = tuple(v.contiguous() for v in (features, frame, source, target))
        ptrs = [v.data_ptr() for v in (*args, *operands)]
        code = real_source(code, features.dtype)
        runtime().launch(
            [(kernels((code,), features.device)[code], ptrs, rows, 5, 128, 0)],
            torch.cuda.current_stream(features.device).cuda_stream,
        )
    return out


@lru_cache(maxsize=2)
def radial_source(sum_orders):
    cases = []
    for group in range(15):
        rows = [j for j, (_, _, g) in enumerate(local_orders()) if g == group]
        if sum_orders:
            dot = "+".join(f"a[(e*25+{j})*128+c]*b[(e*25+{j})*128+c]" for j in rows)
            lines = f"out[(e*15+{group})*128+c]={dot};"
        else:
            lines = f"Real w=b[(e*15+{group})*128+c];" + "".join(
                f"out[(e*25+{j})*128+c]=a[(e*25+{j})*128+c]*w;" for j in rows
            )
        cases.append(f"case {group}:{{{lines}break;}}")
    return f"""
    extern "C" __global__ void run(const Real* a,const Real* b,Real* out) {{
        long long e=blockIdx.x; int c=threadIdx.x;
        switch(blockIdx.y){{{"".join(cases)}}}
    }}"""


class PairedFrameTile(TiledProgram):
    """Gather both endpoints and rotate matching local-order features in one tile."""

    def __init__(self, *args, pair_layout=None, score_layout=None):
        super().__init__(*args)
        self.score_roles = score_layout or {}
        self.pair_layout = (
            pair_layout[:2]
            if pair_layout is not None
            and self.inputs[0].dtype in (torch.float32, torch.float64)
            and self.source.dtype == self.target.dtype == torch.int64
            else None
        )
        self.degrees = ()
        self.node_score_weights = ()
        self.pack_shared_matrices = False
        if self.pair_layout is not None and self.inputs[0].is_cuda:
            degrees, leaves, weights = pair_layout[2:]
            h, frame = self.inputs[0], self.inputs[5]
            if frame.dtype == h.dtype and all(
                x.is_contiguous() for x in (h, frame, self.source, self.target)
            ):
                device = torch.cuda.get_device_properties(h.device)
                self.pack_shared_matrices = (device.major, device.minor) == (
                    12,
                    0,
                ) and frame.shape[0] >= 4096
                if (
                    weights
                    and frame.ndim == 2
                    and frame.shape[1] == 165
                    and not any(self.dependent[j] for j in weights)
                    and use_node_projection(
                        h.shape[0],
                        frame.shape[0],
                        device.total_memory,
                        h.element_size(),
                    )
                ):
                    self.node_score_weights = weights
                if all(
                    i in self.expressions and self.expressions[i][1] == leaves
                    for i in degrees
                ):
                    self.degrees = degrees

    def matrix(self, i, rows, columns):
        if (
            not self.pack_shared_matrices
            or self.dependent[i]
            or min(rows, columns) < 32
        ):
            return super().matrix(i, rows, columns)
        key = ("row_major", i, rows, columns)
        if key not in self.shared:
            self.shared[key] = super().matrix(i, rows, columns).contiguous()
        return self.shared[key]

    def expression_inputs(self, i):
        if self.degrees and i in self.expressions:
            leaves = self.expressions[i][1]
            if all(j in leaves for j in self.degrees):
                roots, self.degrees = self.degrees, ()
                if not any(j in self.values for j in roots):
                    rows = self.end - self.begin
                    x = self.inputs[0]
                    outputs = [x.new_empty((rows, self.nodes[j][1])) for j in roots]
                    if rows:
                        code = paired_source("degree")
                        operands = (
                            x,
                            self.inputs[5][self.begin : self.end],
                            self.source,
                            self.target,
                            *outputs,
                        )
                        code = real_source(code, x.dtype)
                        runtime().launch(
                            [
                                (
                                    kernels((code,), x.device)[code],
                                    [v.data_ptr() for v in operands],
                                    rows,
                                    4,
                                    128,
                                    0,
                                )
                            ],
                            torch.cuda.current_stream(x.device).cuda_stream,
                        )
                    self.values.update(zip(roots, outputs))
                    for root in roots:
                        for child in self.dependencies["value", root]:
                            self.release(*child)
        return super().expression_inputs(i)

    def value(self, i, destination=None):
        if i in self.score_roles:
            return tile_score(self, i, destination)
        if destination is not None and (
            not destination.is_contiguous() or i in self.values
        ):
            return destination.copy_(self.value(i))
        if self.pair_layout is None:
            return super().value(i, destination)
        pair, roles = self.pair_layout
        if i != pair and i not in roles:
            return super().value(i, destination)
        if i in self.values:
            return self.values[i]
        _, size, args, _ = self.nodes[i]
        role = roles.get(i)
        rows = self.end - self.begin
        out = (
            destination
            if destination is not None
            else self.inputs[0].new_empty((rows, size))
        )
        if i == pair or (role == 2 and args[0] == pair and pair not in self.values):
            weights = self.value(args[1]).contiguous() if i != pair else None
            if weights is not None and weights.size(0) != rows:
                return super().value(i, destination)
            code = paired_source("weighted" if weights is not None else "plain")
            operands = [
                self.inputs[0],
                self.inputs[5][self.begin : self.end],
                self.source,
                self.target,
                out,
            ]
            ptrs = [v.data_ptr() for v in operands] + [
                weights.data_ptr() if weights is not None else 0
            ]
            groups = 5
        else:
            a, b = (
                (args[2], args[1])
                if role == 0
                else (args[0], args[2])
                if role == 1
                else (args[0], args[1])
            )
            x, w = self.value(a).contiguous(), self.value(b).contiguous()
            if x.size(0) != rows or w.size(0) != rows:
                return super().value(i, destination)
            code = radial_source(role == 1)
            ptrs = [x.data_ptr(), w.data_ptr(), out.data_ptr()]
            groups = 15
        if rows:
            code = real_source(code, out.dtype)
            runtime().launch(
                [(kernels((code,), out.device)[code], ptrs, rows, groups, 128, 0)],
                torch.cuda.current_stream(out.device).cuda_stream,
            )
        for dep in self.dependencies["value", i]:
            self.release(*dep)
        self.values[i] = out
        return out


@lru_cache(maxsize=16)
def paired_tile(nodes):
    layout = paired_layout(nodes)
    score = score_roles(nodes)
    if layout is not None or score:
        return partial(PairedFrameTile, pair_layout=layout, score_layout=score)
    return TiledProgram
