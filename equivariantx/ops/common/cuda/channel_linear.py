"""CUDA shared channel maps with fused path scaling, layout and bias."""

from functools import lru_cache

import torch

from ....utils.autograd import forward_ad_active
from ....utils.metadata import parse_metadata
from ...precision import validate_uniform
from ..torch.channel_linear import ChannelLinear
from .pointwise import evaluate as pointwise
from .pointwise import launch


@lru_cache(maxsize=128)
def scale_expression(blocks):
    """Generate one piecewise-constant normalization for a parameter vector."""
    start, terms = 0, []
    for width, scale in blocks:
        start += width
        terms.append((start, f"T({scale:.17g})"))
    expression = " : ".join(f"i < {end} ? {value}" for end, value in terms[:-1])
    return (
        "out[i] = p0[i] * ("
        + (expression + " : " if expression else "")
        + terms[-1][1]
        + ");"
    )


@torch.library.custom_op("eqx::path_scale", mutates_args=(), device_types="cuda")
def scale_cuda(metadata: str, weight: torch.Tensor) -> torch.Tensor:
    """Scale contiguous parameter blocks without storing a coefficient array."""
    validate_uniform((weight,))
    blocks = parse_metadata(metadata)
    if not blocks or weight.numel() != sum(n for n, _ in blocks):
        raise ValueError("Parameter blocks must cover the weight vector.")
    return pointwise(
        weight.new_empty(weight.shape), (weight.contiguous(),), scale_expression(blocks)
    )


@scale_cuda.register_fake
def scale_fake(metadata, weight):
    return weight.new_empty(weight.shape)


def setup_scale(ctx, inputs, output):
    ctx.metadata_key = inputs[0]


def scale_backward(ctx, gradient):
    return None, scale_cuda(ctx.metadata_key, gradient)


scale_cuda.register_autograd(scale_backward, setup_context=setup_scale)


def scale_parameters(weight, blocks):
    """Normalize shared path weights once before the edge program."""
    if not blocks or len(blocks) == 1 and blocks[0][1] == 1:
        return weight
    if len(blocks) == 1:
        return weight * blocks[0][1]
    if forward_ad_active():
        parts = weight.reshape(-1).split([n for n, _ in blocks])
        return torch.cat(
            [part * scale for part, (_, scale) in zip(parts, blocks)]
        ).reshape_as(weight)
    return scale_cuda(repr(blocks), weight)


@lru_cache(maxsize=128)
def channel_tiles(metadata):
    """Plan independent dense channel matrices in their native feature layout."""
    storage, (inputs, outputs, paths, biases, _) = parse_metadata(metadata)
    by_output = {j: (i, start, scale) for i, j, start, scale in paths}
    bias = {j: start for j, start, _ in biases}
    if (
        len(by_output) != len(paths)
        or len(paths) != len(outputs)
        or len(bias) != len(biases)
        or any(min(inputs[i][1], outputs[j][1]) < 32 for i, j, _, _ in paths)
    ):
        return None
    wide = min(c for _, c in inputs) >= 128
    rows, inner = (64, 16) if wide else (32, 8)
    din = sum(d * c for d, c in inputs)
    dout = sum(d * c for d, c in outputs)
    cases, group, sy = [], 0, 0
    for j, (dim, co) in enumerate(outputs):
        i, start, scale = by_output[j]
        ci = inputs[i][1]
        sx = sum(d * c for d, c in inputs[:i])
        cols = (co + 63) // 64
        end = group + dim * cols
        cases.append(f"""
            if (blockIdx.y < {end}) {{
                int tile = blockIdx.y - {group};
                for (long long row=((long long)blockIdx.x*{dim}+tile/{cols})*TM;
                     row<n*{dim}; row+=(long long)gridDim.x*{dim}*TM)
                    product<{dim},{ci},{co},{bias.get(j, -1)}>(
                        x+{sx}, w+{start}, b, y+{sy}, xs, ws, n, row,
                        (tile%{cols})*TN, float({float(scale).hex()}));
                return;
            }}
        """)
        group, sy = end, sy + dim * co
    if group > 65535:
        return None
    source = f"""
    constexpr int TM={rows}, TN=64, TK={inner}, TX=16, TY=8, RM=TM/TY, RN=TN/TX;
    template<int D,int CI,int CO,int B>
    __device__ __forceinline__ void product(const float* x,const float* w,const float* b,
        float* y,float (&xs)[TM][TK+1],float (&ws)[TK][TN],long long n,
        long long row,int col,float scale) {{
        int t=threadIdx.x, tx=t%TX, ty=t/TX;
        float sum[RM][RN]={{}};
        for (int k=0;k<CI;k+=TK) {{
            for (int s=t;s<TM*TK;s+=TX*TY) {{
                long long u=row+s/TK; int c=k+s%TK;
                xs[s/TK][s%TK]=(u<n*D && c<CI)
                    ? x[(u/D)*{din}+{"c*D+u%D" if storage == "mul_ir" else "(u%D)*CI+c"}] : 0.f;
            }}
            for (int s=t;s<TK*TN;s+=TX*TY) {{
                int c=k+s/TN, v=col+s%TN;
                ws[s/TN][s%TN]=(c<CI && v<CO) ? w[(long long)c*CO+v]*scale : 0.f;
            }}
            __syncthreads();
            #pragma unroll
            for (int z=0;z<TK;++z) {{
                #pragma unroll
                for (int a=0;a<RM;++a)
                    #pragma unroll
                    for (int h=0;h<RN;++h)
                        sum[a][h]=fmaf(xs[ty*RM+a][z],ws[z][tx+h*TX],sum[a][h]);
            }}
            __syncthreads();
        }}
        #pragma unroll
        for (int a=0;a<RM;++a) {{
            long long u=row+ty*RM+a;
            #pragma unroll
            for (int h=0;h<RN;++h) {{
                int v=col+tx+h*TX;
                if (u<n*D && v<CO) {{
                    float val=sum[a][h];
                    if (B>=0) val+=b[B+v];
                    y[(u/D)*{dout}+{"v*D+u%D" if storage == "mul_ir" else "(u%D)*CO+v"}]=val;
                }}
            }}
        }}
    }}
    extern "C" __global__ void run(const float* x,const float* w,const float* b,
                                  float* y,long long n) {{
        __shared__ float xs[TM][TK+1], ws[TK][TN];
        {"".join(cases)}
    }}"""
    return source, rows, group


@torch.library.custom_op("eqx::channel_linear", mutates_args=(), device_types="cuda")
def evaluate(
    metadata: str, features: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Apply independent shared channel maps without expanded coefficients."""
    validate_uniform((features, weight, bias))
    if features.ndim != 2 or weight.ndim != 1 or bias.ndim != 1:
        raise ValueError("Channel maps require matrices and shared parameter vectors.")
    storage, (inputs, outputs, paths, biases, groups) = parse_metadata(metadata)
    din = sum(dim * mul for dim, mul in inputs)
    dout = sum(dim * mul for dim, mul in outputs)
    if storage not in ("ir_mul", "mul_ir") or features.shape[-1] != din:
        raise ValueError("Invalid channel layout or feature dimension.")
    if weight.numel() != sum(inputs[i][1] * outputs[j][1] for i, j, _, _ in paths):
        raise ValueError("Invalid channel weight dimension.")
    if bias.numel() != sum(size for _, _, size in biases):
        raise ValueError("Invalid channel bias dimension.")
    result = features.new_empty((features.shape[0], dout))
    if not result.numel():
        return result
    if (
        features.dtype == torch.float32
        and features.shape[0] >= 64
        and all(t.is_contiguous() for t in (features, weight, bias))
        and (plan := channel_tiles(metadata)) is not None
    ):
        source, rows, groups = plan
        n = features.shape[0]
        launch(
            source,
            (features, weight, bias, result),
            (n,),
            ((n + rows - 1) // rows) * 128,
            threads=128,
            groups=groups,
        )
        return result
    offsets = [sum(d * m for d, m in inputs[:i]) for i in range(len(inputs))]
    cases, start = [], 0
    for j, (dim, co) in enumerate(outputs):
        if not dim * co:
            continue
        component = (
            f"(c-{start}) % {dim}" if storage == "mul_ir" else f"(c-{start}) / {co}"
        )
        channel = (
            f"(c-{start}) / {dim}" if storage == "mul_ir" else f"(c-{start}) % {co}"
        )
        terms = []
        for index, destination, sw, scale in paths:
            if destination != j:
                continue
            ci = inputs[index][1]
            pos = f"u*{dim}+m" if storage == "mul_ir" else f"m*{ci}+u"
            terms.append(f"""
                for (int u=0; u<{ci}; ++u)
                    total += p0[row*{features.stride(0)}+({offsets[index]}+{pos})*{features.stride(1)}]
                        * (p1[({sw}+u*{co}+v)*{weight.stride(0)}] * T({scale:.17g}));
            """)
        for destination, offset, size in biases:
            if destination == j:
                terms.append(f"total += p2[({offset}+v)*{bias.stride(0)}];")
        cases.append(f"""
            if (c>={start} && c<{start + dim * co}) {{
                int m={component}, v={channel}; T total=0;
                {"".join(terms)}
                out[i]=total;
            }}
        """)
        start += dim * co
    return pointwise(
        result,
        (features, weight, bias),
        f"I row=i/{dout}; int c=i%{dout}; {''.join(cases)}",
    )


@evaluate.register_fake
def fake(metadata, features, weight, bias):
    storage, (_, outputs, _, _, _) = parse_metadata(metadata)
    return features.new_empty((features.shape[0], sum(d * m for d, m in outputs)))


def setup_context(ctx, inputs, output):
    ctx.kernel_metadata, features, weight, bias = inputs
    ctx.bias_numel = bias.numel()
    ctx.save_for_backward(features, weight)


evaluate.register_autograd(ChannelLinear.backward, setup_context=setup_context)
