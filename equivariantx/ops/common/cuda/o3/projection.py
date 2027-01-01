"""On-chip TF32 projection of independent O(3) convolution paths."""

import os
from functools import lru_cache

import torch

from .....utils.metadata import parse_metadata
from ..reduction import prepare_graph
from ..runtime import kernels, runtime
from .segmented import independent_paths, sparse

# One 16x8x8 MMA consumes four radial and two projection entries per lane.
# Pack both operands once, with the radial rows in destination order.
PACK = r"""
extern "C" __global__ void run(
    const float* h, const float* w, const long long* order,
    unsigned* a, unsigned* b, int edges, int k, int width) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = t % 32;
    const int rows = (edges + 31) / 32 * 32 * k / 4;
    if (t < rows) {
        const int row = t / (4 * k) * 16 + lane / 4;
        const int col = t / 32 % (k / 8) * 8 + lane % 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row + i % 2 * 8;
            float f = r < edges ? h[order[r] * k + col + i / 2 * 4] : 0.f;
            asm("cvt.rn.tf32.f32 %0,%1;" : "=r"(a[t * 4 + i]) : "f"(f));
        }
    } else {
        t -= rows;
        const int row = t / 256 % (k / 8) * 8 + lane % 4;
        const int col = t / (32 * k) * 64 + t / 32 % 8 * 8 + lane / 4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float f = col < width ? w[(row + i * 4) * width + col] : 0.f;
            asm("cvt.rn.tf32.f32 %0,%1;" : "=r"(b[t * 2 + i]) : "f"(f));
        }
    }
}
"""

# Four warps produce a 32-edge by 128-channel tile, then consume it as
# either two independent 64-channel paths or a slice of a wider path.
PROJECT = r"""
using Real = float;
extern "C" __global__ void run(
    const float* __restrict__ x, const float* __restrict__ y,
    const uint4* radial, const uint2* projection,
    const long long* source, const long long* target, const long long* order,
    float* z, int edges, const float* bias) {
    constexpr int K = RADIAL_WIDTH;
    const int tile = blockIdx.x;
    const int base = tile * 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ int index[32], node[32], src[32];
    __shared__ float q[32][136];
    if (warp == 0) {
        const int e = base + lane < edges ? order[base + lane] : 0;
        index[lane] = e;
        node[lane] = target[e];
        src[lane] = source[e];
    }
    const int m = 16 * (warp / 2) + lane / 4, n = (warp % 2) * 64;
    radial += (2 * tile + warp / 2) * (4 * K) + lane;
    projection += (FIRST + 2 * blockIdx.y + warp % 2) * (32 * K) + lane;
    x += 128 * blockIdx.y;
    z += 128 * blockIdx.y;
    float v[8][4] = {};
    #pragma unroll 2
    for (int k = 0; k < K / 8; k++) {
        const uint4 a = radial[k * 32];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint2 b = projection[k * 256 + j * 32];
            asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(v[j][0]), "+f"(v[j][1]), "+f"(v[j][2]), "+f"(v[j][3])
                : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        #pragma unroll
        for (int i = 0; i < 4; i++)
            q[m + 8 * (i / 2)][n + j * 8 + 2 * (lane % 4) + i % 2] = v[j][i];
    }
    __syncthreads();
"""


def consume(path, dims, affine):
    xo, yo, zo, channels, _, a, b, d, offset, _, _ = path
    warps = min(channels, 128) // 32
    bias = f" + bias[{offset} + 128 * blockIdx.y + c]" if affine else ""
    features, harmonics, outputs = dims
    x = [f"x[{features}LL * src[i] + {xo + channels * m} + c]" for m in range(a)]
    y = [f"y[{harmonics}LL * index[i] + {yo + m}]" for m in range(b)]
    terms = "\n".join(
        f"acc[{m}] = fmaf(weight, {v}, acc[{m}]);"
        for m, v in enumerate(sparse(path, x, y))
    )
    return f"""
    {{
        const int c = lane + 32 * (warp % {warps});
        constexpr int rows = {warps * 8};
        int i = (warp / {warps}) * rows;
        const int end = min(edges - base, i + rows);
        while (i < end) {{
            const int dest = node[i];
            float acc[{d}] = {{}};
            do {{
                float weight = q[i][{offset % 128} + c]{bias};
                {terms}
                ++i;
            }} while (i < end && node[i] == dest);
            #pragma unroll
            for (int m = 0; m < {d}; ++m)
                atomicAdd(z + {outputs}LL * dest + {zo} + {channels} * m + c, acc[m]);
        }}
    }}
    """


@lru_cache(maxsize=64)
def projection_plan(metadata, dims, width, columns, device, affine, small):
    if not independent_paths(metadata, dims[2]):
        return None
    paths = parse_metadata(metadata)[0]
    channels = paths[0][3]
    if (
        channels not in (64, 128, 256, 512, 1024)
        or (width == 128 and channels > 512)
        or (width == 128 and channels == 64 and small)
        or (width == 128 and not affine and len(paths) > 32)
        or columns != len(paths) * channels
        or any(
            path[3] != channels or path[8] != i * channels or max(path[5:8]) > 11
            for i, path in enumerate(paths)
        )
    ):
        return None
    count = max(1, 128 // channels)
    codes = []
    for start in range(0, len(paths), count):
        block = paths[start : start + count]
        code = PROJECT.replace("RADIAL_WIDTH", str(width)).replace(
            "FIRST", str(block[0][8] // 64)
        )
        codes.append(code + "".join(consume(p, dims, affine) for p in block) + "}")
    compiled = kernels([PACK, *codes], device)
    return compiled[PACK], [compiled[src] for src in codes], max(1, channels // 128)


def try_projection(metadata, source, target, call, *, bias=None):
    """Keep a wide radial projection on chip for dense TF32 edge tiles."""
    roles, values, outputs, _ = call
    if roles != (4,) or source is None or len(values) != 5:
        return False
    x, h, p, y, _ = values
    z = outputs[0]
    edges = source.numel()
    width, columns = p.shape
    if (
        x.dtype != torch.float32
        or width not in (64, 128)
        or not 16_384 <= edges <= 524_288
        or not 640 <= columns <= 24_576
        or not 16 * z.size(0) <= edges <= 128 * z.size(0)
        or h.size(0) != edges
        or y.size(0) != edges
        or x.size(0) >= 2**31
        or not torch.backends.cuda.matmul.allow_tf32
        or torch.are_deterministic_algorithms_enabled()
        or os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"
        or torch.cuda.get_device_capability(x.device) != (12, 0)
    ):
        return False
    dims = x.size(1), y.size(1), z.size(1)
    plan = projection_plan(
        metadata, dims, width, columns, x.device, bias is not None, edges < 49_152
    )
    if plan is None:
        return False
    pack, phases, slices = plan
    tiles = (edges + 31) // 32
    order = prepare_graph(source, target, 1)
    a = h.new_empty(tiles * 32, width)
    b = h.new_empty(width, (columns + 127) // 128 * 128)
    args = [v.data_ptr() for v in (h, p, order, a, b)]
    args.extend((edges, width, columns))
    blocks = (a.numel() // 4 + b.numel() // 2) // 128
    launches = [(pack, args, blocks, 1, 128, 0)]
    args = [v.data_ptr() for v in (x, y, a, b, source, target, order, z)]
    args.extend((edges, 0 if bias is None else bias.data_ptr()))
    launches.extend((kernel, args, tiles, slices, 128, 0) for kernel in phases)
    runtime().launch(launches, torch.cuda.current_stream(x.device).cuda_stream)
    return True
