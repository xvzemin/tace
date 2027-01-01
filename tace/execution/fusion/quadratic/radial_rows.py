################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Shared radial rows and incoming CG segments for frozen TACE force graphs."""

import torch

from equivariantx.ops.common.cuda.o3.convolution import contract_direct
from equivariantx.ops.common.cuda.o3.segmented import (
    contract_segments,
    incoming_segments,
    segment_plan,
)
from equivariantx.ops.common.cuda.pointwise import launch
from equivariantx.ops.common.cuda.runtime import runtime
from equivariantx.utils.autograd import forward_ad_active

from ..matching import tracing_rows
from .projection import padded_rows, project, project_vjp, saved_rows
from .radial import RadialParameters, radial_heads
from .tangent_kernels import adjoint_plan, heads, image_plan

MIN_SEGMENT_EDGES = 16_384
MIN_IMAGE_ADJOINT_EDGES = 30_000


class FrozenRows:
    """Reuse the edge order only while species and periodic topology are fixed."""

    group_radial_rows = False
    fixed_rows = None
    min_radial_edges = MIN_SEGMENT_EDGES

    def species_order(self, types):
        if (
            self.group_radial_rows
            and self.fixed_rows is None
            and not tracing_rows(types)
            and not forward_ad_active()
            and not torch.is_autocast_enabled("cuda")
            and 64 <= len(types) <= 1152
        ):
            from ..species_matrix import species_order

            return species_order(types, self.num_elements)
        return None

    def balanced_rows(self, index, nodes):
        """Build a fixed number of incoming segments for changing topologies."""
        if (
            not self.group_radial_rows
            or not self.projection_edge_limit
            or tracing_rows(index)
        ):
            return None
        edges = index.shape[1]
        if not (
            64 <= nodes <= 1152
            and 2048 <= edges <= min(65536, self.projection_edge_limit)
        ):
            return None
        ids = torch.arange(edges, device=index.device)
        parts = 8 if nodes < 640 else 4
        return [ids, ids, *incoming_segments(*index.long(), nodes, partitions=parts)]

    def bind_topology(self, data):
        if self.group_radial_rows:
            from ..channel_matrix import bind_species

            self.fixed_rows = topology_rows(
                data["edge_index"],
                data["edge_shifts"],
                data["node_type"],
                self.projection_edge_limit,
            )
            if self.fixed_rows is not None:
                bind_species(self, data["node_type"])

    def radial_rows(self, length, types, index):
        if not self.group_radial_rows or length.dtype != torch.float64:
            return None
        if self.fixed_rows is not None:
            return self.fixed_rows
        balanced = self.balanced_rows(index, types.size(0))
        if balanced is not None:
            return balanced
        n = length.size(0)
        if (
            isinstance(n, int)
            and not self.min_radial_edges <= n <= self.projection_edge_limit
        ):
            return None
        src, dst = index.long().contiguous()
        return list(
            segment_rows(
                length.detach(),
                types[src].long(),
                types[dst].long(),
                src,
                dst,
                types.size(0),
                self.projection_edge_limit,
                self.min_radial_edges,
            )
        )


def tile_size(n):
    return padded_rows((n + 3) // 4)


def supports_row_plan(device):
    return torch.cuda.get_device_capability(device) == (12, 0)


ROW_HASH = """
extern "C" __global__ void run(const unsigned long long* r, const long long* st,
 const long long* tt, int* table, int* slots, long long n, long long mask) {
 for (int e=blockIdx.x*blockDim.x+threadIdx.x; e<n; e+=gridDim.x*blockDim.x) {
   unsigned long long a=r[e], s=st[e], t=tt[e];
   auto h=a ^ (((s<<32)|t)*0x9e3779b97f4a7c15ULL);
   h=(h^(h>>30))*0xbf58476d1ce4e5b9ULL; h=(h^(h>>27))*0x94d049bb133111ebULL;
   int p=(h^(h>>31))&mask;
   while (true) {
     int old=atomicCAS(table+p,-1,e);
     if (old<0) break;
     if (r[old]==a && st[old]==s && tt[old]==t) {
       atomicMin(table+p,e); break;
     }
     p=(p+1)&mask;
   }
   slots[e]=p;
 }
}"""


def unique_rows(r, st, tt):
    n = len(st)
    capacity = 1 << (2 * n - 1).bit_length()
    table = torch.full((capacity,), -1, dtype=torch.int32, device=r.device)
    slots = torch.empty(n, dtype=torch.int32, device=r.device)
    launch(
        ROW_HASH,
        (r.contiguous(), st.contiguous(), tt.contiguous(), table, slots),
        (n, capacity - 1),
        n,
    )
    first = table[slots]
    keep = first == torch.arange(n, dtype=torch.int32, device=r.device)
    reps = keep.nonzero(as_tuple=True)[0]
    if reps.numel() * 8 <= n * 7:
        inverse = (keep.cumsum(0) - 1)[first]
        return reps, inverse
    return None


def topology_rows(index, shifts, types, limit):
    """Share reverse radial rows only for identical ordered endpoint types."""
    from equivariantx.utils import undirected_edge_pairs

    src, dst = index
    if not src.numel() or src.numel() > 2 * limit:
        return None
    pairs = undirected_edge_pairs(index, shifts, num_nodes=len(types))
    edges = torch.arange(len(src), device=src.device)
    first = torch.where(
        types[src] == types[dst], pairs.representatives[pairs.inverse], edges
    )
    keep = first == edges
    reps = edges[keep]
    if len(reps) > limit:
        return None
    inverse = (keep.cumsum(0) - 1)[first]
    return [
        reps,
        inverse,
        *incoming_segments(
            src,
            dst,
            len(types),
            split=8 if len(types) < 768 else 0,
            min_images=3,
        ),
    ]


@torch.library.custom_op(
    "eqx_oam_l_rows::segments", mutates_args=(), device_types="cuda"
)
def segment_rows(
    r: torch.Tensor,
    st: torch.Tensor,
    tt: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    nodes: int,
    limit: int,
    dense_min: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plan the deep interactions once for the current geometry."""
    n = src.numel()
    capture = torch.cuda.is_current_stream_capturing()
    if dense_min and not dense_min <= n <= limit:
        ids = torch.arange(n, device=r.device)
        return (
            ids,
            ids.clone(),
            ids[:0].clone(),
            st.new_empty(0, dtype=torch.int32),
            st.new_empty((0, 0), dtype=torch.int32),
        )
    rows = (
        unique_rows(r, st, tt)
        if not capture and MIN_SEGMENT_EDGES <= n <= 2 * limit
        else None
    )
    if n < MIN_SEGMENT_EDGES or (len(rows[0]) if rows is not None else n) > limit:
        return (
            st.new_empty(padded_rows(saved_rows(n, limit))),
            st.new_empty(0),
            st.new_empty(0),
            st.new_empty(0, dtype=torch.int32),
            st.new_empty((0, 0), dtype=torch.int32),
        )
    if rows is None:
        ids = torch.arange(n, device=r.device)
        rows = ids, ids.clone()
    segments = incoming_segments(
        src,
        dst,
        nodes,
        split=8 if nodes < 768 and not capture else 0,
        min_images=0 if capture else 3,
    )
    return *rows, *segments


@segment_rows.register_fake
def segment_shapes(r, st, tt, src, dst, nodes, limit, dense_min=0):
    size = torch.library.get_ctx().new_dynamic_size
    edges = size()
    return (
        st.new_empty(size()),
        st.new_empty(src.size(0) if dense_min else edges),
        st.new_empty(edges),
        st.new_empty(size(), dtype=torch.int32),
        st.new_empty((size(), size(max=2)), dtype=torch.int32),
    )


@torch.library.custom_op("eqx_oam_l_rows::plan", mutates_args=(), device_types="cuda")
def row_plan(
    r: torch.Tensor, st: torch.Tensor, tt: torch.Tensor, limit: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group equal FP64 distances and ordered species without merging physical edges."""
    n = r.shape[0]
    if r.numel() != n or st.shape != (n,) or tt.shape != (n,):
        raise ValueError(
            "Expected one distance and two species indices per directed edge."
        )
    if (
        70_000 <= n <= min(limit, 1 << 29)
        and not torch.cuda.is_current_stream_capturing()
        and r.dtype == torch.float64
        and st.dtype == tt.dtype == torch.int64
    ):
        rows = unique_rows(r, st, tt)
        if rows is not None:
            reps, inverse = rows
            tile = tile_size(len(reps))
            keys, order = torch.sort((inverse // tile).int(), stable=True)
            bounds = torch.arange(
                (len(reps) + tile - 1) // tile + 1, dtype=keys.dtype, device=r.device
            )
            return reps, inverse, order, torch.searchsorted(keys, bounds)
    # Its length also describes every projection cache in the exported graph.
    cache_rows = padded_rows(saved_rows(n, limit))
    return st.new_empty(cache_rows, dtype=torch.int64), *(
        st.new_empty(0, dtype=torch.int64) for _ in range(3)
    )


@row_plan.register_fake
def plan_shapes(r, st, tt, limit):
    ctx = torch.library.get_ctx()
    edges = ctx.new_dynamic_size()
    return tuple(
        st.new_empty(n, dtype=torch.int64)
        for n in (ctx.new_dynamic_size(), edges, edges, ctx.new_dynamic_size(max=5))
    )


def segment_forward(meta, src, x, y, w, shape, rows, matrix=False):
    inverse, order, offsets, owners = rows
    if owners.size(1) and not matrix:
        # Replays use a fixed row count even if the input topology changes.
        segment_plan(
            meta,
            (x.size(1), w.size(1), y.size(1), shape.size(1)),
            0,
            x.device,
            dtype=x.dtype,
        )
    z = x.new_zeros(shape.shape) if owners.size(1) else x.new_empty(shape.shape)
    contract_segments(
        meta, src, x, y, w, z, inverse, order, offsets, owners, matrix=matrix
    )
    return z


def segment_backward(
    meta, src, dst, x, y, cache, g, dx, dy, dr, dot, rows, matrix=False
):
    inverse, order, offsets, owners = rows
    dims = x.size(1), cache.size(1), y.size(1), g.size(1)
    if not matrix and owners.size(1) == 2 and len(src) >= MIN_IMAGE_ADJOINT_EDGES:
        adjoint_plan(
            meta, dims, x.device, True, True, dtype=x.dtype, paired=True, ordered=True
        )
        plan = image_plan(meta, dims, x.device, x.dtype)
        a, b, n = owners, offsets, len(owners)
    else:
        plan = adjoint_plan(
            meta,
            dims,
            x.device,
            True,
            True,
            dtype=x.dtype,
            paired=True,
            ordered=True,
            matrix=matrix,
        )
        a, b, n = src, dst, len(src)
    args = [v.data_ptr() for v in (x, y, cache, g, dx, dy, dr, a, b)]
    args.extend((n, dot.data_ptr(), inverse.data_ptr(), order.data_ptr()))
    if matrix:
        args.append(g.size(0))
    runtime().launch(
        [(k, args, (n + 3) // 4, warps, 128, 0) for k, warps in plan],
        torch.cuda.current_stream(x.device).cuda_stream,
    )


@torch.library.custom_op(
    "eqx_oam_l_rows::project", mutates_args=(), device_types="cuda"
)
def row_project(
    x: torch.Tensor,
    y: torch.Tensor,
    r: torch.Tensor,
    f: torch.Tensor,
    df: torch.Tensor,
    st: torch.Tensor,
    tt: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    shape: torch.Tensor,
    packed: list[torch.Tensor],
    eps1: float,
    eps2: float,
    meta: str,
    limit: int,
    rows: list[torch.Tensor],
    matrix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reps, inverse = rows[:2]
    if not inverse.numel():
        return project(
            x, y, r, f, df, st, tt, src, dst, shape, packed, eps1, eps2, meta, limit
        )
    p = RadialParameters(*packed, eps1, eps2)
    h, d = radial_heads(p, f[reps], st[reps], tt[reps])
    w = x.new_empty((padded_rows(len(h)), p.projection.size(1)))[: len(h)]
    torch.addmm(p.projection_bias, h, p.projection, out=w)
    if len(rows) == 5:
        z = segment_forward(meta, src, x, y, w, shape, rows[1:], matrix)
        return z, d[inverse], w
    z = x.new_zeros(shape.shape)
    contract_direct(
        meta,
        src,
        dst,
        [((4,), (x, w, w[:0], y, z), (z,), False)],
        pair_index=inverse,
        input_order=True,
    )
    return z, d[inverse], w


@row_project.register_fake
def project_shapes(
    x,
    y,
    r,
    f,
    df,
    st,
    tt,
    src,
    dst,
    shape,
    packed,
    eps1,
    eps2,
    meta,
    limit,
    rows,
    matrix=False,
):
    return (
        x.new_empty(shape.shape),
        x.new_empty((y.shape[0], 1)),
        x.new_empty((rows[0].shape[0], packed[-1].shape[0])),
    )


@torch.library.custom_op("eqx_oam_l_rows::vjp", mutates_args=(), device_types="cuda")
def row_vjp(
    x: torch.Tensor,
    y: torch.Tensor,
    r: torch.Tensor,
    f: torch.Tensor,
    df: torch.Tensor,
    st: torch.Tensor,
    tt: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    g: torch.Tensor,
    gd: torch.Tensor,
    cache: torch.Tensor,
    packed: list[torch.Tensor],
    eps1: float,
    eps2: float,
    meta: str,
    limit: int,
    rows: list[torch.Tensor],
    matrix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reps, inverse, order, offsets = rows[:4]
    if not inverse.numel():
        return project_vjp(
            x,
            y,
            r,
            f,
            df,
            st,
            tt,
            src,
            dst,
            g,
            gd,
            cache,
            packed,
            eps1,
            eps2,
            meta,
            limit,
        )
    p = RadialParameters(*packed, eps1, eps2)
    _, _, dh, dd = heads(p, f[reps], df[reps], st[reps], tt[reps])
    dx, dy, dr = torch.zeros_like(x), torch.zeros_like(y), gd * dd[inverse]
    g = g.contiguous()
    dims = x.size(1), cache.size(1), y.size(1), g.size(1)
    if len(rows) == 5:
        segment_backward(
            meta,
            src,
            dst,
            x,
            y,
            cache,
            g,
            dx,
            dy,
            dr,
            dh @ p.projection,
            rows[1:],
            matrix,
        )
        return dx, dy, dr.to(r.dtype)
    plan = adjoint_plan(
        meta, dims, x.device, True, True, dtype=x.dtype, paired=True, row_tiles=True
    )
    tile = tile_size(len(reps))
    scratch = x.new_empty((min(len(reps), tile), dims[1]))
    args = [v.data_ptr() for v in (x, y, cache, g, dx, dy, dr, src, dst)]
    stream = torch.cuda.current_stream(x.device).cuda_stream
    for group, lo in enumerate(range(0, len(reps), tile)):
        size = min(tile, len(reps) - lo)
        dot = torch.mm(dh[lo : lo + size], p.projection, out=scratch[:size])
        # Each directed edge keeps its own harmonic, radial and source-node adjoints.
        params = [
            *args,
            len(src),
            dot.data_ptr(),
            inverse.data_ptr(),
            lo,
            order.data_ptr(),
            offsets.data_ptr(),
            group,
        ]
        groups = len(offsets) - 1
        work = max(2 * size, (len(src) + groups - 1) // groups)
        blocks = (min(len(src), work) + 3) // 4
        runtime().launch(
            [(k, params, blocks, warps, 128, 0) for k, warps in plan], stream
        )
    return dx, dy, dr.to(r.dtype)


@row_vjp.register_fake
def grad_shapes(x, y, r, *args):
    return torch.empty_like(x), torch.empty_like(y), torch.empty_like(r)


def context(ctx, inputs, output):
    (
        x,
        y,
        r,
        f,
        df,
        st,
        tt,
        src,
        dst,
        _,
        packed,
        ctx.eps1,
        ctx.eps2,
        ctx.meta,
        ctx.limit,
        rows,
        ctx.matrix,
    ) = inputs
    ctx.num_rows = len(rows)
    ctx.mark_non_differentiable(output[2])
    ctx.save_for_backward(x, y, r, f, df, st, tt, src, dst, output[2], *rows, *packed)


def reverse(ctx, g, gd, unused):
    x, y, r, f, df, st, tt, src, dst, cache, *extra = ctx.saved_tensors
    rows, p = extra[: ctx.num_rows], extra[ctx.num_rows :]
    grads = row_vjp(
        x,
        y,
        r,
        f,
        df,
        st,
        tt,
        src,
        dst,
        g,
        gd,
        cache,
        p,
        ctx.eps1,
        ctx.eps2,
        ctx.meta,
        ctx.limit,
        rows,
        ctx.matrix,
    )
    return (
        *grads,
        *(None,) * 7,
        [None] * len(p),
        None,
        None,
        None,
        None,
        [None] * len(rows),
        None,
    )


row_project.register_autograd(reverse, setup_context=context)
