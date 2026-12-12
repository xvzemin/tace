"""Exact radial-row reuse for single-rank frozen OAM-L force graphs."""

import torch

from equivariantx.ops.common.cuda.o3.convolution import contract_direct
from equivariantx.ops.common.cuda.pointwise import launch
from equivariantx.ops.common.cuda.runtime import runtime

from .projection import padded_rows, project, project_vjp, saved_rows
from .radial import RadialParameters, radial_heads
from .tangent_kernels import adjoint_plan, heads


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reps, inverse, _, _ = rows
    if not inverse.numel():
        return project(
            x, y, r, f, df, st, tt, src, dst, shape, packed, eps1, eps2, meta, limit
        )
    p = RadialParameters(*packed, eps1, eps2)
    h, d = radial_heads(p, f[reps], st[reps], tt[reps])
    w = x.new_empty((padded_rows(len(h)), p.projection.size(1)))[: len(h)]
    torch.addmm(p.projection_bias, h, p.projection, out=w)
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
    x, y, r, f, df, st, tt, src, dst, shape, packed, eps1, eps2, meta, limit, rows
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reps, inverse, order, offsets = rows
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
    plan = adjoint_plan(meta, dims, x.device, True, True, paired=True, row_tiles=True)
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
    ) = inputs
    ctx.mark_non_differentiable(output[2])
    ctx.save_for_backward(x, y, r, f, df, st, tt, src, dst, output[2], *rows, *packed)


def reverse(ctx, g, gd, unused):
    x, y, r, f, df, st, tt, src, dst, cache, rep, inv, order, offsets, *p = (
        ctx.saved_tensors
    )
    rows = [rep, inv, order, offsets]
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
    )


row_project.register_autograd(reverse, setup_context=context)
