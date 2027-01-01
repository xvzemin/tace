################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Degree-major matrix projections for frozen CUDA interactions and products."""

from functools import lru_cache

import torch

from equivariantx.ops.common.cuda.pointwise import launch, real_source
from equivariantx.ops.common.cuda.runtime import kernels, runtime
from equivariantx.utils.autograd import forward_ad_active
from tace.models.linear import linear_weights

from .common import FrozenTensors
from .matching import tracing_rows


def matrix_enabled(x):
    return (
        not tracing_rows(x)
        and x.is_cuda
        and x.dtype in (torch.float32, torch.float64)
        and not forward_ad_active()
        and not torch.jit.is_tracing()
        and not torch.is_autocast_enabled("cuda")
    )


def prepare_down(rep):
    """Pack one immutable channel matrix per output irrep."""
    for inter in rep.interactions[1:]:
        if not hasattr(inter.rejector, "eqx_tp"):
            continue
        linear = inter.linear_down
        paths = linear.instructions
        if (
            len(paths) != len(linear.irreps_in)
            or len(paths) != len(linear.irreps_out)
            or any(p.i_in != i or p.i_out != i for i, p in enumerate(paths))
            or linear.bias is None
            or any(co % 64 for co, _ in linear.irreps_out)
        ):
            continue
        inter.matrix_dims = tuple(ir.dim for _, ir in linear.irreps_out)
        inter.matrix_down = FrozenTensors(
            w * p.path_weight
            for w, p in zip(linear_weights(linear), paths, strict=True)
        )


def supports_matrix(inter, x, rows):
    return (
        hasattr(inter, "matrix_down")
        and matrix_enabled(x)
        and rows is not None
        and len(rows) == 4
        and (rows[0] is None or rows[0].numel() > 0)
        and rows[-1].size(1) < 2
    )


@lru_cache(maxsize=32)
def layout_source(spec):
    if any(co % 64 for _, co in spec):
        raise ValueError("The CUDA layout requires complete 64-channel tiles.")
    body = []
    width = sum(d * co for d, co in spec)
    offset = 0
    for d, co in spec:
        for m in range(d):
            for c in range(0, co, 64):
                body.append(f"""{{
                    long long a={offset}LL*size+(u*{d}+{m})*{co}+{c}+lane;
                    long long b=row*{width}+{offset + c * d + m}+lane*{d};
                    if(reverse)y[a]=x[b];else y[b]=x[a];}}""")
        offset += d * co
    return f"""
    extern "C" __global__ void run(const Real* x,Real* y,const long long* order,
        long long size,long long count,long long reverse) {{
      long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x,u=t/64;
      int lane=t%64;
      if(u>=size)return;
      long long row=order ? order[u]:u;
      if(row>=count)return;
      {"".join(body)}
    }}"""


def restore(x, spec, order, count, reverse=False):
    size = len(order) if order is not None else count
    src = real_source(layout_source(spec), x.dtype)
    kernel = kernels([src], x.device)[src]
    x = x.contiguous()
    y = x.new_empty((size if reverse else count, sum(d * co for d, co in spec)))
    if reverse and size != count:
        y.zero_()
    args = [
        x.data_ptr(),
        y.data_ptr(),
        0 if order is None else order.data_ptr(),
        size,
        count,
        int(reverse),
    ]
    runtime().launch(
        [(kernel, args, (size + 1) // 2, 1, 128, 0)],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return y


def multiply(x, dims, weights, bias=None, reverse=False):
    n = x.size(0)
    axes = [(d, *w.shape[-2:]) for d, w in zip(dims, weights, strict=True)]
    y = x.new_empty(n, sum(d * (ci if reverse else co) for d, ci, co in axes))
    a, b = 0, 0
    for k, ((d, ci, co), w) in enumerate(zip(axes, weights, strict=True)):
        if reverse:
            ci, co, w = co, ci, w.transpose(-1, -2)
        rows = n * d
        u = x.view(-1).narrow(0, a, rows * ci).view(rows, ci)
        v = y.view(-1).narrow(0, b, rows * co).view(rows, co)
        if w.ndim == 3:
            torch.bmm(u.view(w.size(0), -1, ci), w, out=v.view(w.size(0), -1, co))
        elif k == 0 and bias is not None:
            torch.addmm(bias, u, w, out=v)
        else:
            torch.mm(u, w, out=v)
        a += rows * ci
        b += rows * co
    return y


class Projection(torch.autograd.Function):
    """Project each degree directly from its contiguous (node*m, path*channel) block."""

    @staticmethod
    def forward(ctx, x, dims, weights, bias, order, count):
        ctx.spec = tuple((d, w.shape[-1]) for d, w in zip(dims, weights, strict=True))
        ctx.dims, ctx.weights, ctx.order = dims, weights, order
        return restore(multiply(x, dims, weights, bias), ctx.spec, order, count)

    @staticmethod
    def backward(ctx, g):
        dy = restore(g, ctx.spec, ctx.order, g.size(0), True)
        return (
            multiply(dy, ctx.dims, ctx.weights, reverse=True),
            None,
            None,
            None,
            None,
            None,
        )


def project_down(inter, z, matrix):
    if matrix:
        return Projection.apply(
            z,
            inter.matrix_dims,
            inter.matrix_down(),
            inter.linear_down.bias,
            None,
            z.size(0),
        )
    return inter.linear_down(inter.rejector.reshape_out(z))


class JointAngular(torch.autograd.Function):
    """Write order one and the gated or self-coupled order two into GEMM inputs."""

    @staticmethod
    def forward(ctx, x, y, gate, meta, blocks, order):
        from .mixture.product import source, unpack
        from .quadratic.product_kernels import square_source

        ctx.save_for_backward(x, y, gate, order)
        ctx.meta, ctx.blocks = meta, blocks
        n = x.size(0) if order is None else order.size(0)
        width = sum((a + b) * d for _, _, a, b, d in blocks)
        out = x.new_empty((n, width)) if order is None else x.new_zeros((n, width))
        if y is None:
            src, groups, _ = square_source(meta, False, matrix=blocks)
            launch(
                real_source(src, x.dtype),
                (x, x, out, order),
                (x.size(0), n),
                n * 64,
                groups=groups,
                threads=128,
            )
        else:
            launch(
                real_source(source(meta, False, blocks), x.dtype),
                (x, y, gate, out),
                (0 if order is None else order.data_ptr(), x.size(0), n),
                n * unpack(meta)[2],
                threads=128,
            )
        return out

    @staticmethod
    def backward(ctx, g):
        from .mixture.product import source, unpack
        from .quadratic.product_kernels import square_source

        x, y, gate, order = ctx.saved_tensors
        n = g.size(0)
        if y is None:
            src, groups, _ = square_source(ctx.meta, True, matrix=ctx.blocks)
            dx = torch.empty_like(x)
            launch(
                real_source(src, x.dtype),
                (x, g.contiguous(), dx, order),
                (x.size(0), n),
                n * 64,
                groups=groups,
                threads=128,
            )
            return dx, None, None, None, None, None
        grads = [torch.zeros_like(v) for v in (x, y, gate)]
        launch(
            real_source(source(ctx.meta, True, ctx.blocks), x.dtype),
            (x, y, gate, g.contiguous(), *grads),
            (0 if order is None else order.data_ptr(), x.size(0), n),
            n * unpack(ctx.meta)[2],
            threads=128,
        )
        return *grads, None, None, None


def joint_product(x, y, gate, meta, blocks, weights, bias, order=None):
    packed = JointAngular.apply(
        x.contiguous(),
        None if y is None else y.contiguous(),
        None if gate is None else gate.contiguous(),
        meta,
        blocks,
        order,
    )
    dims = tuple(block[-1] for block in blocks)
    return Projection.apply(packed, dims, weights, bias, order, x.size(0))


def grouped_product(x, y, gate, meta, paths, weights, species):
    from .species_matrix import SpeciesProjection

    order, ends = species
    paired = tuple(zip(*paths, strict=True))
    blocks = tuple((p[0], q[0], p[3], q[3], p[5]) for p, q in paired)
    packed = JointAngular.apply(
        x.contiguous(),
        None if y is None else y.contiguous(),
        None if gate is None else gate.contiguous(),
        meta,
        blocks,
        order,
    )
    return SpeciesProjection.apply(packed, paired, weights, order, ends)


def bind_species(rep, types):
    """Materialize only tiles used by a fixed species assignment, once per binding."""
    if not 32 <= len(types) <= 1152 or not hasattr(rep.products[0], "bind_species"):
        return
    order = types.argsort()
    ids, counts = types[order].unique_consecutive(return_counts=True)
    width = 16 if len(ids) <= 8 or len(types) >= 768 else 8
    chunks = (counts + width - 1) // width
    owners = ids.repeat_interleave(chunks)
    padding = chunks * width - counts
    slots = torch.arange(len(order), device=order.device) + (
        padding.cumsum(0) - padding
    ).repeat_interleave(counts)
    permutation = order.new_full((len(owners) * width,), len(order)).scatter_(
        0, slots, order
    )
    for product in rep.products:
        if hasattr(product, "bind_species"):
            product.bind_species(permutation, owners)


def species_matrices(paths, weights, owners):
    blocks, mats = [], []
    for first, second in zip(*paths, strict=True):
        s, _, _, a, co, d, _ = first
        t, _, _, b, _, _, _ = second
        blocks.append((s, t, a, b, d))
        parts = []
        for table, (_, offset, _, ci, _, _, scale) in zip(
            weights, (first, second), strict=True
        ):
            view = table[:, offset : offset + ci * co].view(table.size(0), ci, co)
            parts.append(view.index_select(0, owners) * scale)
        mats.append(torch.cat(parts, 1))
    return tuple(blocks), tuple(mats)
