"""Segmented sparse O(3) convolutions with independent radial rows."""

from collections import defaultdict
from functools import lru_cache

import torch

from .....utils.metadata import parse_metadata
from ..pointwise import real_source
from ..reduction import prepare_graph
from ..runtime import kernels, runtime


@lru_cache(maxsize=128)
def independent_paths(metadata, output_dim):
    """Check that every output component is written by exactly one path."""
    paths, _, unweighted, *geometry = parse_metadata(metadata)
    if unweighted or geometry or not paths:
        return False
    end = 0
    for path in sorted(paths, key=lambda p: p[2]):
        if path[2] != end or path[3] % 32 or path[4] != 1 or path[8] < 0:
            return False
        end += path[3] * path[7]
    return end == output_dim


def incoming_segments(
    source, target, num_nodes, *, split=0, min_images=0, partitions=0
):
    """Group incoming edges by destination or by ordered pairs of sites."""
    keys, order = torch.sort(target * num_nodes + source)
    if min_images:
        pairs, counts = keys.unique_consecutive(return_counts=True)
        if pairs.numel() * min_images <= keys.numel():
            owners = torch.stack((pairs // num_nodes, pairs % num_nodes), dim=1)
            ptr = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
            return order, ptr.int(), owners.int()
    nodes = torch.arange(num_nodes + 1, device=keys.device)
    ptr = torch.searchsorted(keys, nodes * num_nodes)
    if partitions:
        # Static grid for replay: every target owns the same number of warps,
        # including empty targets. Edge counts and offsets stay on device.
        part = torch.arange(partitions, device=keys.device)
        start = ptr[:-1, None] + ptr.diff()[:, None] * part // partitions
        owners = nodes[:-1].int().repeat_interleave(partitions)
        return order, torch.cat((start.flatten(), ptr[-1:])).int(), owners[:, None]
    if split:
        counts = (ptr.diff() + split - 1) // split
        owners = nodes[:-1].repeat_interleave(counts)
        first = counts.cumsum(0) - counts
        part = torch.arange(len(owners), device=keys.device) - first[owners]
        start = ptr[owners] + part * split
        return order, torch.cat((start, ptr[-1:])).int(), owners.int()[:, None]
    return order, ptr.int(), ptr.new_empty((num_nodes, 0), dtype=torch.int32)


def wide_path_groups(paths):
    return len(paths) >= 32 and all(p[3] == 64 and max(p[5:8]) <= 11 for p in paths)


def try_segmented(metadata, source, target, call, pair_index):
    """Select a destination warp for large, independent FP32/FP64 CG paths."""
    roles, values, outputs, _ = call
    if (
        roles != (4,)
        or source is None
        or not 65_536 <= source.numel() < 2**31
        or values[0].dtype not in (torch.float32, torch.float64)
        or outputs[0].size(0) < 768
        or values[3].size(0) != source.numel()
        or values[1].size(0) == 1
        or (pair_index is not None and pair_index.ndim != 1)
        or torch.are_deterministic_algorithms_enabled()
        or torch.cuda.get_device_capability(source.device) != (12, 0)
    ):
        return False
    x, w, _, y = values[:4]
    z = outputs[0]
    paths = parse_metadata(metadata)[0]
    if not wide_path_groups(paths) or not independent_paths(metadata, z.size(1)):
        return False
    order, ptr = prepare_graph(source, target, 1, z.size(0))
    owners = ptr.new_empty((z.size(0), 0), dtype=torch.int32)
    contract_segments(
        metadata, source, x, y, w, z, pair_index, order, ptr.int(), owners
    )
    return True


def dot(terms):
    acc = "Real(0)"
    for a, b in terms:
        acc = f"fma({a},{b},{acc})"
    return acc


def sparse(path, x, y):
    *_, size, _, scale, terms = path
    return [
        dot(
            (f"(Real({val * scale:.17e})*{x[a]})", y[b])
            for a, b, k, val in terms
            if k == out
        )
        for out in range(size)
    ]


def matrix_slots(paths):
    """Map independently written paths to per-degree (node*m, path*channel) blocks."""
    blocks = defaultdict(list)
    for path in sorted(paths, key=lambda p: p[2]):
        blocks[path[7]].append(path)
    slots = {}
    for d, group in blocks.items():
        start = group[0][2]
        width = sum(p[3] for p in group)
        column = 0
        for path in group:
            if path[2] != start + column * d:
                raise ValueError("Matrix output needs contiguous paths per degree.")
            slots[path[2]] = (start, d, width, column)
            column += path[3]
    return slots


def component_offset(slots, offset, width, m, node):
    if slots is None:
        return offset + width * m
    start, d, columns, c = slots[offset]
    return f"{start}LL*nodes+({node}*{d}+{m})*{columns}+{c}"


def segment_source(paths, dims, mode, slots=None):
    features, weights, harmonics, outputs = dims
    images = mode == 2
    start = [
        f"""
extern "C" __global__ void run(
 const Real* X, const Real* Y, const Real* W, const long long* src,
 const long long* order, const int* ptr, const int* owners, const long long* row,
 Real* Z, long long n{", long long nodes" if slots else ""}) {{
 const int c=threadIdx.x%32+32*blockIdx.y;
 for(int id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32; id<n; id+=gridDim.x*(blockDim.x/32)) {{
 const int i={"owners[2*id]" if images else "owners[id]" if mode else "id"};
 Real* out=Z+{"" if slots else f"{outputs}LL*i+"}c;"""
    ]
    loop = [
        f"""for(int k=ptr[id];k<ptr[id+1];++k){{
 const long long e=order[k];
 const Real* y=Y+{harmonics}LL*e;
 const Real* w=W+{weights}LL*(row ? row[e] : e)+c;"""
    ]
    edge = "owners[2*id+1]" if images else "src[e]"
    (start if images else loop).append(f"const Real* x=X+{features}LL*{edge}+c;")
    end = []
    for t, path in enumerate(paths):
        xo, yo, zo, width, _, a, b, d, wo, _, _ = path
        x = [f"x[{xo + width * m}]" for m in range(a)]
        y = [f"y[{yo + m}]" for m in range(b)]
        acc = [f"a{t}_{m}" for m in range(b if images else d)]
        start.extend(f"Real {v}=0.f;" for v in acc)
        loop.append(f"Real w{t}=w[{wo}];")
        for u, v in zip(acc, y if images else sparse(path, x, y), strict=True):
            loop.append(f"{u}=fma(w{t},{v},{u});")
        for m, v in enumerate(sparse(path, x, acc) if images else acc):
            dest = component_offset(slots, zo, width, m, "i")
            end.append(f"atomicAdd(out+{dest},{v});" if mode else f"out[{dest}]={v};")
    return "\n".join([*start, *loop, "}", *end, "}}"])


def path_groups(paths, column, size):
    groups = defaultdict(list)
    for path in paths:
        groups[path[3], path[column]].append(path)
    for group in groups.values():
        for i in range(0, len(group), size):
            yield group[i : i + size]


@lru_cache(maxsize=64)
def segment_plan(metadata, dims, mode, device, *, dtype, matrix=False):
    paths = parse_metadata(metadata)[0]
    if not independent_paths(metadata, dims[-1]):
        raise ValueError(
            "Expected separate weighted channel-wise paths with whole warps."
        )
    # Reuse a source irrep across paths, or one harmonic across periodic images.
    size = (12, 4, 8)[mode] if wide_path_groups(paths) else 4
    groups = list(path_groups(paths, int(mode == 2), size))
    slots = matrix_slots(paths) if matrix else None
    code = [
        real_source(segment_source(group, dims, mode, slots), dtype) for group in groups
    ]
    compiled = kernels(code, device)
    return [(compiled[s], g[0][3] // 32) for s, g in zip(code, groups, strict=True)]


def contract_segments(
    metadata, source, x, y, w, z, rows, order, ptr, owners, *, matrix=False
):
    """Write independent FP32/FP64 path outputs, summing images before coupling."""
    if any(t.dtype != x.dtype or t.device != x.device for t in (y, w, z)):
        raise ValueError("Segmented CGTP operands must share a dtype and device.")
    count, mode = owners.shape
    if not count:
        return
    dims = x.size(1), w.size(1), y.size(1), z.size(1)
    args = [
        v.data_ptr() if v is not None else 0
        for v in (x, y, w, source, order, ptr, owners, rows, z)
    ]
    args.append(count)
    blocks = min(65535, (count + 3) // 4)
    plan = segment_plan(metadata, dims, mode, x.device, dtype=x.dtype, matrix=matrix)
    if matrix:
        args.append(z.size(0))
    runtime().launch(
        [(kernel, args, blocks, warps, 128, 0) for kernel, warps in plan],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
