################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Frame transformations for frozen rotary attention."""

from functools import lru_cache
from math import prod

import torch

from equivariantx.ops.common.cuda.pointwise import real_source
from equivariantx.ops.common.cuda.runtime import kernels, runtime
from equivariantx.utils.frame_program import rotate
from equivariantx.utils.metadata import compact_metadata, parse_metadata
from equivariantx.utils.program import Program

from .expressions import attention_seeds, packed_layout, paired_features
from .layout import local_orders

OUTPUT_FRAME = (1, (1600, 165, 1600), ("frozen_output_rotation",))
ENDPOINT_MATRIX = (1, (3200, 165), ("frozen_endpoint_matrix",))
ATTENTION_SEEDS = "rotated_attention_seeds"


@lru_cache(maxsize=32)
def lower_attention_seeds(metadata):
    """Replace only a complete four-head rotation and weighted-softmax pullback."""
    nodes, roots = parse_metadata(metadata)
    if not any(
        op == "product" and data[0][2] and data[0][2][0] == "frozen_expansion"
        for op, _, _, data in nodes
    ):
        return metadata
    frames = [
        (data[1], i)
        for i, (op, _, _, data) in enumerate(nodes)
        if op == "product" and data[0] == OUTPUT_FRAME
    ]
    if sorted(role for role, _ in frames) != [0, 1, 2]:
        return metadata
    dx, dw, y = (i for _, i in sorted(frames))
    x, w, _ = nodes[y][2]
    gx = nodes[dx][2][2]
    if (
        nodes[x][1] != 1600
        or nodes[w][1] != 165
        or nodes[dx][2][1] != w
        or nodes[dw][2][0] != x
        or nodes[dw][2][2] != gx
    ):
        return metadata
    if nodes[gx][:2] != ("mul", 1600):
        return metadata
    g = nodes[gx][2][0]
    if nodes[g][:2] != ("input", 1600) or nodes[g][3][1] != "target":
        return metadata
    p = Program(nodes)
    stats = tuple(
        p.input(nodes[g][3][0] - 3 + j, "target", n)
        for j, n in enumerate((1600, 4, 4, 1600, 4))
    )
    cutoff = p.input(4, "edge", 1)
    for score, (op, size, _, data) in enumerate(nodes):
        if (op, size) != ("input", 4) or data[1] != "edge":
            continue
        ds, dy, dc = attention_seeds(p, score, y, stats, cutoff, 4, 64)
        if dy != gx or max(ds, dc) >= len(nodes):
            continue
        inputs = (x, w, score, cutoff, *stats)
        outs = (ds, dc, dx, dw)
        if max(inputs) >= min(outs):
            return metadata
        rows = list(nodes)
        for k, i in enumerate(outs):
            width = nodes[i][1]
            tag = (
                1,
                (1600, 165, 4, 1, 1600, 4, 4, 1600, 4, width),
                (ATTENTION_SEEDS, k),
            )
            rows[i] = "product", width, (*inputs, score), (tag, len(inputs), 0)
        return compact_metadata(repr((tuple(rows), roots)))
    return metadata


@lru_cache(maxsize=1)
def attention_seed_source():
    order = local_positions()
    sections = [[] for _ in range(4)]
    matrix_rows = []
    for l in range(5):
        d = 2 * l + 1
        off = l * (4 * l * l - 1) // 3
        # A matrix derivative couples one local row to one global row.
        matrix_rows.extend(
            (order[l * l + j] << 5) + l * l + k for j in range(d) for k in range(d)
        )
        for j in range(d):
            ix = order[l * l + j]
            dot = "".join(
                f"a=fma(w[{off + j * d + k}],g[{(l * l + k) * 64}+c],a);"
                for k in range(d)
            )
            sections[(l * l + j) % 4].append(
                f"{{Real a=0.f;{dot}v=fma(a,x[{ix * 64}+c],v);dx[{ix * 64}+c]=a*alpha[h];}}"
            )
    cases = "".join(
        f"case {i}:{{{''.join(body)} break;}}" for i, body in enumerate(sections)
    )
    return f"""
    __device__ __constant__ unsigned short angular_pair[165] = {{{",".join(map(str, matrix_rows))}}};
    extern "C" __global__ void run(const Real* local,const Real* w,const Real* score,
        const Real* cut,const Real* node_dot,const Real* den,const Real* mx,
        const Real* grad,const Real* dden,const long long* dst,
        Real* ds,Real* dc,Real* dx,Real* dw){{
      long long e=blockIdx.x,n=dst[e];int t=threadIdx.x,c=t%64,r=t/64,h=c/16;
      __shared__ Real x[1600],g[1600],alpha[4],q[4],ex[4],part[16];
      for(int j=t;j<1600;j+=256){{x[j]=local[e*1600+j];g[j]=grad[n*1600+j];}}
      Real s=cut[e];if(t<4){{ex[t]=exp(score[e*4+t]-mx[n*4+t]);q[t]=ex[t]*(1.f/den[n*4+t]);alpha[t]=q[t]*(s*s);}}
      __syncthreads();dx+=e*1600;w+=e*165;Real v=0.f;
      switch(r){{{cases}}}
      for(int j=8;j;j>>=1)v+=__shfl_down_sync(0xffffffff,v,j,16);
      if(!(t%16))part[t/16]=v;
      __syncthreads();
      if(t<4){{Real a=(part[t]+part[4+t])+(part[8+t]+part[12+t]);
        Real b=q[t]*(s*a-node_dot[n*4+t])+ex[t]*dden[n*4+t];
        ds[e*4+t]=s*b;v=b+(q[t]*s)*a;
      }}else v=0.f;
      if(t<32){{v+=__shfl_down_sync(0xffffffff,v,2);v+=__shfl_down_sync(0xffffffff,v,1);if(!t)dc[e]=v;}}
      for(int m=t/32;m<165;m+=8){{
        int pair=angular_pair[m],lane=t%32,u=64*(pair>>5)+lane,b=64*(pair&31)+lane;
        Real a=x[u]*(g[b]*alpha[lane/16])+x[u+32]*(g[b+32]*alpha[2+lane/16]);
        for(int j=16;j;j>>=1)a+=__shfl_down_sync(0xffffffff,a,j);
        if(!lane)dw[e*165+m]=a;
      }}
    }}"""


def rotated_attention_seeds(inputs, target):
    """Compute score, cutoff, local feature and rotation derivatives in one edge tile."""
    if (
        len(inputs) != 9
        or target.ndim != 1
        or not target.is_cuda
        or target.dtype != torch.int64
    ):
        raise ValueError("Invalid operands for a frozen attention pullback.")
    x, head_dot = inputs[0], inputs[4]
    if head_dot.ndim != 2:
        raise ValueError("Expected one four-head dot product per receiver.")
    edges, nodes = len(target), len(head_dot)
    rows = (edges,) * 4 + (nodes,) * 5
    widths = (1600, 165, 4, 1, 4, 4, 4, 1600, 4)
    if (
        x.dtype not in (torch.float32, torch.float64)
        or (edges and not nodes)
        or any(
            v.device != target.device
            or v.dtype != x.dtype
            or not v.ndim
            or v.size(0) != n
            or prod(v.shape[1:]) != width
            for v, n, width in zip(inputs, rows, widths, strict=True)
        )
    ):
        raise ValueError("Invalid operands for a frozen attention pullback.")
    result = tuple(x.new_empty((edges, k)) for k in (4, 1, 1600, 165))
    if edges:
        args = (*(v.contiguous() for v in inputs), target.contiguous(), *result)
        code = attention_seed_source()
        code = real_source(code, x.dtype)
        runtime().launch(
            [
                (
                    kernels((code,), x.device)[code],
                    [a.data_ptr() for a in args],
                    edges,
                    1,
                    256,
                    0,
                )
            ],
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    return result


def node_head_dot_source():
    return """
    extern "C" __global__ void run(const Real* x,const Real* g,Real* out){
        long long n=blockIdx.x;int t=threadIdx.x,c=t%64;
        Real v=0.f;
        for(int j=t/64;j<25;j+=4){
            long long i=(n*25+j)*64+c;v=fma(x[i],g[i],v);
        }
        for(int s=8;s;s>>=1)v+=__shfl_down_sync(0xffffffff,v,s,16);
        __shared__ Real part[16];
        if(!(t%16))part[t/16]=v;
        __syncthreads();
        if(t<4)out[n*4+t]=(part[t]+part[t+4])+(part[t+8]+part[t+12]);
    }"""


def node_head_dot(x, grad):
    """Contract receiver features and their cotangents once per node and head."""
    if (
        not x.is_cuda
        or x.dtype not in (torch.float32, torch.float64)
        or grad.dtype != x.dtype
        or grad.device != x.device
        or not x.ndim
        or not grad.ndim
        or x.size(0) != grad.size(0)
        or prod(x.shape[1:]) != 1600
        or prod(grad.shape[1:]) != 1600
    ):
        raise ValueError(
            "Expected FP32/FP64 receiver features with 25 × 64 components."
        )
    rows = x.shape[0]
    out = x.new_empty((rows, 4))
    if rows:
        a, g = x.contiguous(), grad.contiguous()
        code = node_head_dot_source()
        code = real_source(code, x.dtype)
        runtime().launch(
            [
                (
                    kernels((code,), x.device)[code],
                    [v.data_ptr() for v in (a, g, out)],
                    rows,
                    1,
                    256,
                    0,
                )
            ],
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    return out


@lru_cache(maxsize=1)
def local_positions():
    order = [l * l + row for l, row, _ in local_orders()]
    return tuple(order.index(i) for i in range(25))


def lower_output(nodes, value):
    """Replace an exact local-to-global value rotation in a frozen program."""
    if nodes[value][:2] != ("concat", 1600):
        return nodes
    program = Program(nodes)
    matrix = program.input(6, "edge", 165)
    if matrix >= len(nodes):
        return nodes
    layout = packed_layout(5, 4, 64)
    for i, (op, width, args, _) in enumerate(nodes[:value]):
        if (op, width) != ("concat", 1600) or tuple(nodes[j][1] for j in args) != (
            320,
            512,
            384,
            256,
            128,
        ):
            continue
        if (
            rotate(program, layout, i, matrix, 25, 25, inverse=True, packed=True)
            == value
        ):
            rows = list(nodes)
            rows[value] = ("product", 1600, (i, matrix, i), (OUTPUT_FRAME, 2, 0))
            return tuple(rows)
    return nodes


@lru_cache(maxsize=4)
def output_source(role, reduce=False):
    positions = local_positions()
    cases = []
    for l in range(5):
        d = 2 * l + 1
        off = l * (4 * l * l - 1) // 3
        local = positions[l * l : (l + 1) * (l + 1)]
        if role == 1:
            select = "".join(f"case {r}:row={j};break;" for r, j in enumerate(local))
            body = f"""
                for(int k=c/32;k<{d * d};k+=4){{
                    int row=0;switch(k/{d}){{{select}}}
                    int lane=c%32;
                    const Real* x=a+(e*25+row)*64;
                    const Real* g=b+(e*25+{l * l}+k%{d})*64;
                    Real v=x[lane]*g[lane]+x[lane+32]*g[lane+32];
                    for(int s=16;s;s/=2)v+=__shfl_down_sync(0xffffffffu,v,s);
                    if(!lane)y[e*165+{off}+k]=v;
                }}"""
        else:
            reads = local if role == 2 else range(l * l, (l + 1) * (l + 1))
            writes = range(l * l, (l + 1) * (l + 1)) if role == 2 else local
            body = "".join(
                f"Real x{k}=a[(e*25+{j})*64+c];" for k, j in enumerate(reads)
            )
            for j, col in enumerate(writes):
                terms = "+".join(
                    f"b[e*165+{off + (k * d + j if role == 2 else j * d + k)}]*x{k}"
                    for k in range(d)
                )
                if reduce:
                    body += f"atomicAdd(y+(target[e]*25+{col})*64+c,({terms})*weight[e*4+c/16]);"
                else:
                    body += f"y[(e*25+{col})*64+c]={terms};"
        cases.append(f"case {l}:{{{body}break;}}")
    return f"""
    extern "C" __global__ void run(const Real* a,const Real* b,Real* y
        {",const long long* target,const Real* weight" if reduce else ""}){{
        long long e=blockIdx.x; int c=threadIdx.x;
        switch(blockIdx.y){{{"".join(cases)}}}
    }}"""


def output_frame(a, b, role, destination=None):
    """Apply the output rotation or one of its two input adjoints to an edge tile."""
    rows = a.shape[0]
    width = 165 if role == 1 else 1600
    if (
        role not in (0, 1, 2)
        or not a.is_cuda
        or a.dtype not in (torch.float32, torch.float64)
        or b.device != a.device
        or b.dtype != a.dtype
        or a.shape != (rows, 1600)
        or b.shape != (rows, 1600 if role == 1 else 165)
    ):
        raise ValueError("Invalid operands for a frozen output frame.")
    if destination is not None and (
        destination.shape != (rows, width)
        or destination.device != a.device
        or destination.dtype != a.dtype
    ):
        raise ValueError("Invalid frozen output frame destination.")
    a, b = a.contiguous(), b.contiguous()
    out = (
        destination
        if destination is not None and destination.is_contiguous()
        else a.new_empty((rows, width))
    )
    if rows:
        code = output_source(role)
        code = real_source(code, a.dtype)
        kernel = kernels((code,), a.device)[code]
        runtime().launch(
            [
                (
                    kernel,
                    [v.data_ptr() for v in (a, b, out)],
                    rows,
                    5,
                    128 if role == 1 else 64,
                    0,
                )
            ],
            torch.cuda.current_stream(a.device).cuda_stream,
        )
    return (
        destination.copy_(out)
        if destination is not None and out is not destination
        else out
    )


def lower_endpoint(nodes, outputs):
    """Replace the paired transposed frame rotations of matching endpoint adjoints."""
    endpoints = {kind: i for i, slot, kind in outputs if slot == 0}
    if set(endpoints) != {"source", "target"}:
        return nodes
    left, right = (nodes[endpoints[k]] for k in ("source", "target"))
    if left[:2] != ("slice", 1600) or len(left[2]) != 1:
        return nodes
    (root,) = left[2]
    if left[3] != 0 or right != ("slice", 1600, (root,), 1600):
        return nodes
    op, size, args, indices = nodes[root]
    if op != "scatter" or size != 3200 or len(args) != 1:
        return nodes
    if indices != tuple(
        side * 1600 + angular * 64 + c
        for angular in range(25)
        for side in range(2)
        for c in range(64)
    ):
        return nodes
    (joined,) = args
    op, _, legs, _ = nodes[joined]
    if op != "concat" or len(legs) != 5:
        return nodes
    op, _, vals, shape = nodes[legs[0]]
    if op != "matmul" or shape != (1, 1, 128):
        return nodes
    d0, x0 = (nodes[i] for i in vals)
    if d0[:2] != ("slice", 1) or x0[:2] != ("slice", 128):
        return nodes
    (wigner,), (local,) = d0[2], x0[2]
    if nodes[wigner] != ("input", 165, (), (5, "edge")) or nodes[local][1] != 3200:
        return nodes
    p = Program(nodes)
    positions = local_positions()
    for l, leg in enumerate(legs):
        d = 2 * l + 1
        offset = l * (4 * l * l - 1) // 3
        matrix = p.transpose(p.slice(wigner, offset, d * d), d, d)
        x = p.concatenate(
            [p.slice(local, positions[l * l + k] * 128, 128) for k in range(d)]
        )
        if p.matmul(matrix, x, d, d, 128) != leg:
            return nodes
    rows = list(nodes)
    desc = (1, (3200, 165, 3200), ("frozen_endpoint_adjoint",))
    rows[root] = ("product", 3200, (local, wigner, local), (desc, 2, 0))
    return tuple(rows)


def lower_endpoint_matrix(metadata):
    """Replace the input rotation-matrix pullback of a frozen endpoint pair."""
    nodes, outputs = parse_metadata(metadata)
    roots = [i for i, slot, kind in outputs if (slot, kind) == (5, "edge")]
    pairs = [
        args[:2]
        for op, _, args, desc in nodes
        if op == "product" and desc[0][2] == ("frozen_endpoint_adjoint",)
    ]
    if len(roots) != 1 or len(pairs) != 1:
        return metadata
    (root,), ((local, wigner),) = roots, pairs
    op, size, legs, _ = nodes[root]
    if (
        op != "concat"
        or size != 165
        or len(legs) != 5
        or nodes[local][1] != 3200
        or nodes[wigner] != ("input", 165, (), (5, "edge"))
    ):
        return metadata
    p = Program(nodes)
    pair = paired_features(
        p, p.input(0, "source", 1600), p.input(0, "target", 1600), 25, 64
    )
    pos = local_positions()
    for l, leg in enumerate(legs):
        d = 2 * l + 1
        x = p.concatenate([p.slice(local, pos[l * l + k] * 128, 128) for k in range(d)])
        y = p.transpose(p.slice(pair, l * l * 128, d * 128), d, 128)
        if p.matmul(x, y, d, 128, d) != leg:
            return metadata
    rows = list(nodes)
    rows[root] = ("product", 165, (local, wigner), (ENDPOINT_MATRIX, 1, 0))
    return compact_metadata(repr((tuple(rows), outputs)))


@lru_cache(maxsize=2)
def matrix_source(aligned):
    local, global_rows = [], []
    pos = local_positions()
    for l in range(5):
        for i in range(2 * l + 1):
            for j in range(2 * l + 1):
                local.append(str(pos[l * l + i]))
                global_rows.append(str(l * l + j))
    load = (
        "return reinterpret_cast<const Four*>(x)[i];"
        if aligned
        else "x+=4*i;return Four{x[0],x[1],x[2],x[3]};"
    )
    return f"""
    __device__ __constant__ int local[165]={{{",".join(local)}}},global_row[165]={{{",".join(global_rows)}}};
    struct __align__(16) Four {{ Real x,y,z,w; }};
    __device__ __forceinline__ Four read4(const Real* x,long long i){{{load}}}
    extern "C" __global__ void run(const Real* x,const Real* g,const long long* src,
                                   const long long* dst,Real* out){{
        long long e=blockIdx.x; int lane=threadIdx.x%32;
        long long a=lane<16?src[e]:dst[e];
        for(int m=threadIdx.x/32;m<165;m+=blockDim.x/32){{
            Four h=read4(g,(e*25+local[m])*32+lane);
            Four v=read4(x,(a*25+global_row[m])*16+lane%16);
            Real sum=fma(h.w,v.w,fma(h.z,v.z,fma(h.y,v.y,h.x*v.x)));
            #pragma unroll
            for(int d=16;d>0;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
            if(!lane)out[e*165+m]=sum;
        }}
    }}"""


def endpoint_matrix_adjoint(nodes, local, source, target, destination=None):
    """Pull back two rotated endpoint features to the packed rotation matrices.

    Parameters
    ----------
    nodes : torch.Tensor
        Node features of shape ``(N, 25, 64)`` or ``(N, 1600)``.
    local : torch.Tensor
        Local endpoint cotangents of shape ``(E, 3200)``.
    source, target : torch.Tensor
        Source and target node indices of shape ``(E,)``.
    destination : torch.Tensor, optional
        Output buffer of shape ``(E, 165)``.
    """
    n = local.shape[0]
    if (
        nodes.shape[1:] not in ((1600,), (25, 64))
        or local.shape != (n, 3200)
        or nodes.dtype not in (torch.float32, torch.float64)
        or local.dtype != nodes.dtype
        or not nodes.is_cuda
        or any(v.device != nodes.device for v in (source, target, local))
        or any(v.dtype != torch.int64 or v.shape != (n,) for v in (source, target))
        or (
            destination is not None
            and (
                destination.shape != (n, 165)
                or destination.dtype != nodes.dtype
                or destination.device != nodes.device
            )
        )
    ):
        raise ValueError(
            "Invalid inputs to the frozen FP32/FP64 endpoint matrix adjoint."
        )
    x, g = nodes.flatten(1).contiguous(), local.contiguous()
    out = (
        destination
        if destination is not None and destination.is_contiguous()
        else g.new_empty((n, 165))
    )
    if n:
        src, dst = source.contiguous(), target.contiguous()
        code = matrix_source(((x.data_ptr() | g.data_ptr()) & 15) == 0)
        code = real_source(code, x.dtype)
        kernel = kernels((code,), x.device)[code]
        runtime().launch(
            [(kernel, [a.data_ptr() for a in (x, g, src, dst, out)], n, 1, 256, 0)],
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    return (
        destination.copy_(out)
        if destination is not None and destination is not out
        else out
    )


@lru_cache(maxsize=2)
def endpoint_source(reduce=False):
    cases = []
    positions = local_positions()
    for l in range(5):
        d = 2 * l + 1
        off = l * (4 * l * l - 1) // 3
        reads = ",".join(f"v{k}=x[{positions[l * l + k]}*128+c]" for k in range(d))
        body = [f"case {l}:{{const Real {reads};"]
        for j in range(d):
            body.append("{Real a=0;")
            body.extend(f"a=fma(w[{off + k * d + j}],v{k},a);" for k in range(d))
            column = f"{l * l + j}*64+lane"
            body.append(
                f"atomicAdd(out+{column},a);}}" if reduce else f"out[{column}]=a;}}"
            )
        cases.extend((*body, "break;}"))
    return (
        f"""
    extern "C" __global__ void run(const Real *x,const Real *w,Real *out
        {",const long long* source,const long long* target" if reduce else ""}){{
        long long e=blockIdx.x;int c=threadIdx.x,lane=c&63;
        x+=e*3200;w+=e*165;out+={"(c<64?source[e]:target[e])*1600" if reduce else "e*3200+(c/64)*1600"};
        switch(blockIdx.y){{"""
        + "".join(cases)
        + "}}"
    )


def scatter_frame(local, rotation, target, output, *, weight=None, source=None):
    """Rotate edge features and add them to node rows in place.

    Parameters
    ----------
    local : torch.Tensor
        Local features of shape ``(E, 1600)``, or endpoint derivatives of
        shape ``(E, 3200)`` if ``source`` is given.
    rotation : torch.Tensor
        Packed rotation matrices of shape ``(E, 165)``.
    target : torch.Tensor
        Receiving node indices of shape ``(E,)``.
    output : torch.Tensor
        Contiguous FP32/FP64 node buffer of shape ``(N, 1600)``.
    weight : torch.Tensor, optional
        Attention weights of shape ``(E, 4)`` for a forward reduction.
    source : torch.Tensor, optional
        Sending node indices of shape ``(E,)`` for an endpoint reduction.
    """
    pair = source is not None
    edges = target.numel()
    if (
        pair == (weight is not None)
        or local.dtype not in (torch.float32, torch.float64)
        or not local.is_cuda
        or local.shape != (edges, 3200 if pair else 1600)
        or rotation.shape != (edges, 165)
        or output.ndim != 2
        or output.shape[1] != 1600
        or not output.is_contiguous()
        or target.shape != (edges,)
        or target.dtype != torch.int64
        or (pair and (source.shape != target.shape or source.dtype != target.dtype))
        or (not pair and (weight.shape != (edges, 4) or weight.dtype != local.dtype))
        or any(v.dtype != local.dtype for v in (rotation, output))
    ):
        raise ValueError("Invalid operands for frozen frame accumulation.")
    extra = (source, target) if pair else (target, weight)
    tensors = (local, rotation, output, *extra)
    if any(v.device != output.device for v in tensors):
        raise ValueError("Frozen frame operands must be on the same CUDA device.")
    if edges:
        code = endpoint_source(reduce=True) if pair else output_source(2, reduce=True)
        xs = [v.contiguous() for v in tensors]
        code = real_source(code, output.dtype)
        runtime().launch(
            [
                (
                    kernels((code,), output.device)[code],
                    [v.data_ptr() for v in xs],
                    edges,
                    5,
                    128 if pair else 64,
                    0,
                )
            ],
            torch.cuda.current_stream(output.device).cuda_stream,
        )


def endpoint_adjoint(features, wigner, destination=None):
    """Rotate and split the two local endpoint cotangents of a frozen FP32/FP64 tile.

    Parameters
    ----------
    features : torch.Tensor
        Local endpoint cotangents of shape ``(E, 3200)``.
    wigner : torch.Tensor
        Packed rotation matrices of shape ``(E, 165)``.
    destination : torch.Tensor, optional
        Output buffer of shape ``(E, 3200)``.
    """
    if (
        features.ndim != 2
        or features.shape[1] != 3200
        or wigner.shape != (len(features), 165)
        or features.device != wigner.device
        or not features.is_cuda
        or features.dtype not in (torch.float32, torch.float64)
        or wigner.dtype != features.dtype
        or (
            destination is not None
            and (
                destination.shape != features.shape
                or destination.dtype != features.dtype
                or destination.device != features.device
            )
        )
    ):
        raise ValueError("Invalid inputs to the frozen FP32/FP64 endpoint adjoint.")
    x, w = features.contiguous(), wigner.contiguous()
    out = torch.empty_like(x) if destination is None else destination
    if not out.is_contiguous():
        out = torch.empty_like(x)
    if len(x):
        code = endpoint_source()
        code = real_source(code, x.dtype)
        kernel = kernels((code,), x.device)[code]
        runtime().launch(
            [(kernel, [t.data_ptr() for t in (x, w, out)], len(x), 5, 128, 0)],
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    if destination is not None and out is not destination:
        return destination.copy_(out)
    return out
