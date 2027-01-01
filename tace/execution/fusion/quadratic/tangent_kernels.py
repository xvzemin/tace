################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""CUDA kernels for frozen radial-tangent TACE-L inference."""

from collections import defaultdict
from functools import lru_cache

import torch

from equivariantx.ops.common.cuda.o3.segmented import (
    component_offset,
    matrix_slots,
    path_groups,
)
from equivariantx.ops.common.cuda.o3.segmented import dot as expression
from equivariantx.ops.common.cuda.pointwise import launch, real_source, scalar_type
from equivariantx.ops.common.cuda.runtime import kernels, runtime
from equivariantx.utils.metadata import parse_metadata

from .radial import _kernel


def heads(p, feat, tangent, src, dst):
    e = len(feat)
    h = feat.new_empty(e, 128)
    hdot = torch.empty_like(h)
    d, ddot = (feat.new_empty(e, 1) for _ in range(2))
    code = _kernel(
        scalar_type(src.dtype), p.info_eps, p.density_eps, False, 128, tangent=True
    )
    for start in range(0, e, 32768):
        sl = slice(start, start + 32768)
        pre = feat[sl] @ p.edge
        pre_dot = tangent[sl] @ p.edge
        args = [
            pre,
            src[sl],
            dst[sl],
            *p[1:8],
            h[sl],
            d[sl],
            pre_dot,
            hdot[sl],
            ddot[sl],
        ]
        launch(
            real_source(code, feat.dtype), args, (len(pre),), 32 * len(pre), threads=128
        )
    return h, d, hdot, ddot


def encode_tangent(length, roots, prefactor, weight, scale, *, dual=True):
    width = weight.shape[1]
    if width not in (64, 128):
        raise ValueError("Expected an eight-mode embedding of width 64 or 128.")
    feat = weight.new_empty(len(length), width)
    tangent = torch.empty_like(feat) if dual else feat[:0]
    code = f"""
    extern "C" __global__ void run(const double* r, const double* k,
        const double* prefactor,const Real* weight,Real* feat,Real* tangent,long long n) {{
      int lane=threadIdx.x%32;
      for(long long tile=((long long)blockIdx.x*blockDim.x+threadIdx.x)/32;tile<n*{width // 64};tile+=((long long)blockDim.x*gridDim.x)/32) {{
        long long e=tile/{width // 64};
        int channel=(tile%{width // 64})*64+lane;
        Real basis=0.f,dbasis=0.f;
        if(lane<8) {{
          double a=k[lane],z=r[e]*a,s,c;
          sincos(z,&s,&c);
          double sinc,dsinc;
          if(fabs(z)<1.e-3) {{
            double z2=z*z;
            sinc=1.+z2*(-1./6.+z2*(1./120.-z2/5040.));
            dsinc=z*(-1./3.+z2*(1./30.-z2/840.));
          }} else {{sinc=s/z;dsinc=(c-sinc)/z;}}
          basis=Real(*prefactor*a*sinc);
          dbasis=Real(*prefactor*a*a*dsinc);
        }}
        Real u0=0.f,u1=0.f,du0=0.f,du1=0.f;
        #pragma unroll
        for(int j=0;j<8;++j) {{
          Real bv=__shfl_sync(0xffffffff,basis,j),v=__shfl_sync(0xffffffff,dbasis,j);
          Real w0=weight[{width}*j+channel],w1=weight[{width}*j+32+channel];
          u0=fma(bv,w0,u0);u1=fma(bv,w1,u1);du0=fma(v,w0,du0);du1=fma(v,w1,du1);
        }}
        Real s0=1.f/(1.f+exp(-u0)),s1=1.f/(1.f+exp(-u1)), gain=Real({float(scale).hex()});
        feat[e*{width}+channel]=(u0*s0)*gain;feat[e*{width}+32+channel]=(u1*s1)*gain;
        if ({int(dual)}) {{
          tangent[e*{width}+channel]=du0*s0*(1.f+u0*(1.f-s0))*gain;
          tangent[e*{width}+32+channel]=du1*s1*(1.f+u1*(1.f-s1))*gain;
        }}
      }}
    }}"""
    launch(
        real_source(code, weight.dtype),
        [length.contiguous(), roots, prefactor, weight, feat, tangent],
        (len(length),),
        (width // 2) * len(length),
        threads=128,
    )
    return feat, tangent


def harmonic_reduction(columns, radial=None):
    """Reduce angular derivatives and pack the radial term into the last free lane."""
    code = []
    while columns or radial:
        start = columns[0] if columns else 0
        n = int(bool(columns))
        while n < min(32, len(columns)) and columns[n] == start + n:
            n += 1
        values = [f"dy{b}" for b in columns[:n]]
        columns = columns[n:]
        pack = radial and not columns and n < 32
        if pack:
            values.append("dr")
        size = 1 << (len(values) - 1).bit_length()
        values.extend(["Real(0)"] * (size - len(values)))
        code.append("{")
        stride = 1
        while len(values) > 1:
            next_values = []
            for i, (a, b) in enumerate(zip(values[::2], values[1::2])):
                name = f"v{stride}_{i}"
                code.append(
                    f"Real {name}=((lane & {stride}) ? {b} : {a}) + "
                    f"__shfl_xor_sync(0xffffffff, ((lane & {stride}) ? {a} : {b}), {stride});"
                )
                next_values.append(name)
            values = next_values
            stride *= 2
        code.append(f"Real acc={values[0]};")
        while stride < 32:
            code.append(f"acc+=__shfl_xor_sync(0xffffffff,acc,{stride});")
            stride *= 2
        if n:
            condition = f"if(lane<{n}) " if n < 32 else ""
            code.append(f"{condition}atomicAdd(dy+{start}+lane,acc);")
        if pack:
            code.append(f"if(lane=={n}) atomicAdd({radial},acc);")
            radial = None
        code.append("}")
    return code


def image_adjoint(paths, dims):
    """Reuse the angular cotangent across images, keeping each edge derivative."""
    features, weights, harmonics, outputs = dims
    width = paths[0][3]
    yo, b = paths[0][1], paths[0][6]
    head = [
        f"""
extern "C" __global__ void run(const Real* X, const Real* Y, const Real* W,
    const Real* G, Real* DX, Real* DY, Real* DR, const int* idx, const int* ptr,
    long long n,const Real* WD, const long long* row, const long long* order) {{
    const int id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(id>=n) return;
    const int lane=threadIdx.x%32, c=lane+32*blockIdx.y;
    const int i=idx[2*id],j=idx[2*id+1];
    const Real* x=X+{features}LL*j+c; const Real* g=G+{outputs}LL*i+c;
    Real* dx=DX+{features}LL*j+c;
    """
    ]
    loop = [
        f"""for(int k=ptr[id];k<ptr[id+1];k++){{
    long long e=order[k];
    const Real* y=Y+{harmonics}LL*e+{yo}; Real* dy=DY+{harmonics}LL*e+{yo};
    const Real* w=W+{weights}LL*row[e]+c;
    const Real* wd=WD+{weights}LL*row[e]+c;
    Real dr=0.f;"""
    ]
    loop.extend(f"Real dy{m}=0.f;" for m in range(b))
    tail = defaultdict(list)
    for t, p in enumerate(paths):
        xo, _, zo, _, _, a, _, o, wo, scale, terms = p
        for m in range(b):
            vec = expression(
                [
                    (
                        f"(Real({v * scale:.17e})*g[{zo + width * l}])",
                        f"x[{xo + width * h}]",
                    )
                    for h, k, l, v in terms
                    if k == m
                ]
            )
            head.append(f"Real v{t}_{m}={vec}, u{t}_{m}=0.f;")
            loop.append(
                f"dy{m}=fma(w[{wo}],v{t}_{m},dy{m}); u{t}_{m}=fma(w[{wo}],y[{m}],u{t}_{m});"
            )
        vec = expression([(f"y[{m}]", f"v{t}_{m}") for m in range(b)])
        loop.append(f"dr=fma(wd[{wo}],{vec},dr);")
        for m in range(a):
            tail[xo + width * m].extend(
                (f"(Real({v * scale:.17e})*g[{zo + width * l}])", f"u{t}_{k}")
                for h, k, l, v in terms
                if h == m
            )
    loop.extend(harmonic_reduction(list(range(b)), "DR+e"))
    loop.append("}")
    return "\n".join(
        [
            *head,
            *loop,
            *(f"atomicAdd(dx+{m},{expression(expr)});" for m, expr in tail.items()),
            "}",
        ]
    )


@lru_cache(maxsize=32)
def image_plan(metadata, dims, device, dtype):
    groups = list(path_groups(parse_metadata(metadata)[0], 1, 8))
    code = [real_source(image_adjoint(paths, dims), dtype) for paths in groups]
    compiled = kernels(code, device)
    return [(compiled[s], g[0][3] // 32) for s, g in zip(code, groups, strict=True)]


def adjoint_source(
    paths,
    columns,
    tangent=True,
    node_grad=True,
    *,
    paired=False,
    row_tiles=False,
    ordered=False,
    slots=None,
):
    features, weights, harmonics, outputs = columns
    offset, size = paths[0][0], paths[0][5]
    channels = paths[0][3]
    row = "pair[e]" if paired else "e"
    pair_arg = ", const long long* pair" if paired else ""
    signature = f"""const Real* x, const Real* y, const Real* w,
 const Real* g, Real* dx, Real* dy, Real* dw, const long long* s,
 const long long* t, long long n, const Real* wdot{pair_arg}"""
    if row_tiles:
        entry = f"__device__ __forceinline__ void edge({signature}, long long begin, long long e) {{"
        dot_row = "(pair[e]-begin)"
    else:
        if ordered:
            signature += ", const long long* order"
        if slots:
            signature += ", long long nodes"
        entry = f"""
extern "C" __global__ void run({signature}) {{
 const long long idx = (long long)blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
 if(idx>=n) return;
 const long long e = {"order[idx]" if ordered else "idx"};"""
        dot_row = row
    body = [
        entry
        + f"""
 const int c = threadIdx.x%32 + blockIdx.y*32, lane = threadIdx.x%32;
 const long long i=s[e], j=t[e];
 x += i*{features} + {offset} + c; {f"dx += i*{features} + {offset} + c;" if node_grad else ""}
 g += {"" if slots else f"j*{outputs} + "}c; w+={row}*{weights}+c;
 {f"Real dr=0.f; wdot+={dot_row}*{weights}+c;" if tangent else f"dw+=e*{weights}+c;"}
 y += e*{harmonics}; dy += e*{harmonics};
"""
    ]
    for a in range(size):
        body += [f"const Real x{a}=x[{channels * a}]; Real dx{a}=0.f;"]
    attr_cols = sorted({p[1] + b for p in paths for b in range(p[6])})
    body.extend(f"Real dy{b}=0.f;" for b in attr_cols)
    for _, attr, out, _, _, _, ds, do, weight, factor, cg in paths:
        body.append("{")
        for d in range(do):
            dest = component_offset(slots, out, channels, d, "j")
            body.append(f"const Real z{d}=g[{dest}];")
        body.extend(f"const Real y{b}=y[{attr + b}];" for b in range(ds))
        body.append(f"const Real k=Real({factor:.17g}), wf=k*w[{weight}];")
        # The same coefficient times the node cotangent appears in both adjoints.
        coeffs = sorted({(z, c) for _, _, z, c in cg})
        names = {key: f"p{j}" for j, key in enumerate(coeffs)}
        body.extend(
            f"const Real {name}=Real({c:.17g})*z{z};" for (z, c), name in names.items()
        )
        for row in range(size):
            expr = expression([(names[z, c], f"y{b}") for a, b, z, c in cg if a == row])
            body.append(f"const Real u{row}={expr};")
            if node_grad:
                body.append(f"dx{row}=fma(wf,u{row},dx{row});")
        qw = f"k*{expression([(f'u{i}', f'x{i}') for i in range(size)])}"
        body.append(
            f"dr=fma({qw},wdot[{weight}],dr);" if tangent else f"dw[{weight}]={qw};"
        )
        for local in range(ds):
            expr = expression(
                [(names[z, c], f"x{a}") for a, b, z, c in cg if b == local]
            )
            body.append(f"dy{attr + local}=fma(wf,{expr},dy{attr + local});")
        body.append("}")
    if node_grad:
        body.extend(f"atomicAdd(dx+{channels * i},dx{i});" for i in range(size))
    body.extend(harmonic_reduction(attr_cols, "dw+e" if tangent else None))
    body.append("}")
    if row_tiles:
        body.append(f"""
extern "C" __global__ void run({signature}, long long begin, const long long* order,
 const long long* offsets, long long group) {{
 const long long warp=(long long)blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
 for(long long p=offsets[group]+warp;p<offsets[group+1];p+=gridDim.x*(blockDim.x/32))
   edge(x,y,w,g,dx,dy,dw,s,t,n,wdot,pair,begin,order[p]);
}}""")
    return "\n".join(body)


@lru_cache(maxsize=32)
def adjoint_plan(
    metadata,
    columns,
    device,
    tangent,
    node_grad,
    *,
    dtype,
    paired=False,
    row_tiles=False,
    ordered=False,
    matrix=False,
):
    paths = parse_metadata(metadata)[0]
    groups = list(path_groups(paths, 0, 16))
    slots = matrix_slots(paths) if matrix else None
    code = [
        adjoint_source(
            p,
            columns,
            tangent,
            node_grad,
            paired=paired,
            row_tiles=row_tiles,
            ordered=ordered,
            slots=slots,
        )
        for p in groups
    ]
    code = [real_source(src, dtype) for src in code]
    compiled = kernels(code, device)
    return tuple(
        (compiled[src], p[0][3] // 32) for src, p in zip(code, groups, strict=True)
    )


def coordinate_adjoint(
    metadata, src, dst, x, y, w, g, dx, dy, radial_grad, wdot=None, *, matrix=False
):
    """Return path-weight adjoints or contract them with the radial tangent."""
    count = src.numel()
    if not count:
        return
    dims = (x.shape[1], w.shape[1], y.shape[1], g.shape[1])
    ptrs = [v.data_ptr() for v in (x, y, w, g, dx, dy, radial_grad, src, dst)]
    args = [*ptrs, count, wdot.data_ptr() if wdot is not None else 0]
    if matrix:
        args.append(g.size(0))
    runtime().launch(
        [
            (k, args, (count + 3) // 4, warps, 128, 0)
            for k, warps in adjoint_plan(
                metadata,
                dims,
                x.device,
                wdot is not None,
                dx.numel() != 0,
                dtype=x.dtype,
                matrix=matrix,
            )
        ],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
