################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Frozen degree-wise channel projections for the 7M bilinear product."""

from ast import literal_eval
from functools import lru_cache

import torch

from equivariantx.ops.common.cuda.pointwise import launch, real_source

from ..bilinear import BilinearContraction


def angular_plan(tp):
    tensors = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
    if sorted(ins.i_out for ins in tp.instructions) != list(range(len(tp.irreps_out))):
        raise ValueError("Expected one gated path per output block.")
    channels = tp.irreps_out[0].mul
    rows = []
    for i, ins in enumerate(tp.instructions):
        blocks = tuple(
            (reps.slices()[j].start, reps[j].ir.dim)
            for reps, j in zip(tensors, (ins.i_in1, ins.i_in2, ins.i_out))
        )
        if not (
            ins.connection_mode == "uuu"
            and ins.has_weight
            and ins.path_shape == (channels,)
        ):
            raise ValueError("Expected channel-wise bilinear paths.")
        rows.append((blocks, BilinearContraction.coupling_entries(tp, i)))
    return repr((tuple(r.dim for r in tensors), rows))


@lru_cache(maxsize=16)
def unpack(meta):
    dimensions, rows = literal_eval(meta)
    angular_width = sum(blocks[2][1] for blocks, _ in rows)
    return dimensions, rows, dimensions[2] // angular_width


@lru_cache(maxsize=16)
def source(meta, backward, matrix=()):
    (a, b, c), rows, channels = unpack(meta)
    args = "const Real* X,const Real* B,const Real* T,"
    args += "const Real* G,Real* DX,Real* DB,Real* DT," if backward else "Real* Z,"
    body = [
        f"for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n*{channels};i+=(long long)gridDim.x*blockDim.x){{",
        f"int lane=i%{channels}; long long row=i/{channels};",
    ]
    if matrix:
        args += "const long long* order,long long count,"
        body.append(
            "long long slot=row; if(order)row=order[slot]; if(row>=count)continue;"
        )
    body += [
        f"const Real *x=X+row*{a}, *b=B+row*{b}, *t=T+row*{channels * len(rows)}+lane;",
    ]
    body.append(
        f"const Real* g=G+row*{0 if matrix else c};Real *dx=DX+row*{a},*db=DB+row*{b},*dt=DT+row*{channels * len(rows)}+lane;"
        if backward
        else f"Real* z=Z+row*{0 if matrix else c};"
    )
    linear, quadratic = matrix_offsets(matrix, channels)
    if not backward:
        for (start, d, k), dst in linear.items():
            body.append(f"z[{dst}]=x[{start}+lane*{d}+{k}];")
    used = set()
    for index, (blocks, cg) in enumerate(rows):
        (so, di), (bo, dj), (zo, dk) = blocks
        for v, start, d, columns in (
            ("x", so, di, set(r[0] for r in cg)),
            ("b", bo, dj, set(r[1] for r in cg)),
        ):
            for k in sorted(columns):
                key = (v, start, d, k)
                if key not in used:
                    name = f"{v}{start}_{k}"
                    body.append(f"Real {name}={v}[{start}+lane*{d}+{k}];")
                    if backward:
                        body.append(f"Real d{name}=0.f;")
                    used.add(key)
        body.extend(("{", f"Real gate=t[{channels * index}];"))
        if backward:
            body.append("Real gt=0.f;")
        for k in range(dk):
            dest = quadratic[zo, k] if matrix else f"{zo}+lane*{dk}+{k}"
            body.append("{" + (f"Real adj=g[{dest}], gg=gate*adj;" if backward else ""))
            body.append("Real u=0.f;")
            for i, j, _, co in (r for r in cg if r[2] == k):
                v, w = f"x{so}_{i}", f"b{bo}_{j}"
                coef = f"Real({float(co).hex()})"
                body.append(f"u=fma({v},{coef}*{w},u);")
                if backward:
                    body.extend(
                        (
                            f"d{v}=fma(gg*{coef},{w},d{v});",
                            f"d{w}=fma(gg*{coef},{v},d{w});",
                        )
                    )
            body.extend(
                (
                    "gt=fma(adj,u,gt);" if backward else f"z[{dest}]=gate*u;",
                    "}",
                )
            )
        if backward:
            body.append(f"dt[{channels * index}]=gt;")
        body.append("}")
    if backward:
        for v, start, d, k in sorted(used):
            extra = (
                f"+g[{linear.pop((start, d, k))}]"
                if v == "x" and (start, d, k) in linear
                else ""
            )
            body.append(f"d{v}[{start}+lane*{d}+{k}]=d{v}{start}_{k}{extra};")
        for (start, d, k), dst in linear.items():
            body.append(f"dx[{start}+lane*{d}+{k}]=g[{dst}];")
    return (
        'extern "C" __global__ void run('
        + args
        + "long long n){"
        + "".join(body)
        + "}}"
    )


def matrix_offsets(blocks, channels):
    """Precompute the first- and second-order columns for one GEMM per degree."""
    linear, quadratic = {}, {}
    offset = 0
    for s, t, a, b, d in blocks:
        if a != channels or b % channels:
            raise ValueError("Expected one first-order block and whole channel paths.")
        for k in range(d):
            base = f"{offset}LL*n+(slot*{d}+{k})*{a + b}+lane"
            linear[s, d, k] = base
            for c in range(0, b, channels):
                quadratic[t + c * d, k] = f"{base}+{a + c}"
        offset += (a + b) * d
    return linear, quadratic


@torch.library.custom_op("eqx_tace_7m::angular", mutates_args=(), device_types="cuda")
def angular(
    x: torch.Tensor, b: torch.Tensor, t: torch.Tensor, meta: str, size: int
) -> torch.Tensor:
    z = x.new_empty((x.size(0), size))
    launch(
        real_source(source(meta, False), x.dtype),
        (x.contiguous(), b.contiguous(), t.contiguous(), z),
        (x.size(0),),
        x.size(0) * unpack(meta)[2],
    )
    return z


@angular.register_fake
def fake(x, b, t, meta, size):
    return x.new_empty((x.size(0), size))


@torch.library.custom_op(
    "eqx_tace_7m::angular_vjp", mutates_args=(), device_types="cuda"
)
def vjp(
    x: torch.Tensor, b: torch.Tensor, t: torch.Tensor, g: torch.Tensor, meta: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Output scalars can use only a subset of input blocks.
    outs = [
        torch.zeros_like(v, memory_format=torch.contiguous_format) for v in (x, b, t)
    ]
    launch(
        real_source(source(meta, True), x.dtype),
        (x.contiguous(), b.contiguous(), t.contiguous(), g.contiguous(), *outs),
        (x.size(0),),
        x.size(0) * unpack(meta)[2],
    )
    return tuple(outs)


@vjp.register_fake
def fake_vjp(x, b, t, g, meta):
    return tuple(torch.empty_like(a) for a in (x, b, t))


def setup(ctx, inputs, output):
    x, b, t, ctx.meta, _ = inputs
    ctx.save_for_backward(x, b, t)


def reverse(ctx, g):
    return (*vjp(*ctx.saved_tensors, g, ctx.meta), None, None)


angular.register_autograd(reverse, setup_context=setup)


def matrix_blocks(linear):
    instructions = linear.linear.instructions
    weight = linear.weight
    if not isinstance(weight, torch.nn.ParameterList):
        weight = weight.split([p.path_shape[0] * p.path_shape[1] for p in instructions])
    return {
        p.i_out: (p.i_in, w.detach().double().reshape(p.path_shape) * p.path_weight)
        for p, w in zip(instructions, weight, strict=True)
    }
