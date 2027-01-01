################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Channel-contiguous sparse bilinear programs with bucketed parallel reductions."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch

from equivariantx.ops.common.cuda.runtime import kernels, runtime
from equivariantx.utils.metadata import parse_metadata
from equivariantx.utils.outputs import channel_product_outputs


@lru_cache(maxsize=128)
def resident_source(metadata, program, dtype, count):
    """Generate a bilinear program retaining small angular vectors in registers."""
    C, dims, entries = parse_metadata(metadata)
    large = max(range(3), key=lambda i: dims[i])
    assert all(d <= 26 for d in sorted(dims)[:2])
    terms = parse_metadata(program)
    outputs = {}
    reads = {}
    lines = []

    def read(index, component):
        key = (index, component)
        if key not in reads:
            reads[key] = f"v{len(reads)}"
            lines.append(
                f"const T {reads[key]}=p{index}[n*s{index}+({component}*{C}+c)*t{index}];"
            )
        return reads[key]

    for mapping, role, slot, _ in terms:
        outputs[slot] = dims[role]
    grouped = defaultdict(list)
    for indices, w in entries:
        grouped[indices[large]].append((indices, w))
    # Preload only small vectors; stream the shared high-rank input.
    for mapping, role, slot, _ in terms:
        for axis, index in enumerate(mapping):
            if axis != role and axis != large:
                for d in range(dims[axis]):
                    read(index, d)
    for slot, width in outputs.items():
        if width != dims[large]:
            lines += [f"T y{slot}_{i}=0;" for i in range(width)]
    for row, entries in sorted(grouped.items()):
        # Sharing a high-rank load among both reverse outputs saves bandwidth.
        for mapping, role, slot, _ in terms:
            if role != large:
                read(mapping[large], row)
        large_results = defaultdict(list)
        for mapping, role, slot, _ in terms:
            if role == large:
                factors = []
                for index, w in entries:
                    a, b = [read(mapping[k], index[k]) for k in range(3) if k != role]
                    factors.append(f"T({w:.17g})*({a}*{b})")
                large_results[slot].extend(factors)
            else:
                for index, w in entries:
                    a, b = [read(mapping[k], index[k]) for k in range(3) if k != role]
                    lines.append(f"y{slot}_{index[role]}+=T({w:.17g})*({a}*{b});")
        for slot, factors in large_results.items():
            lines.append(
                f"o{slot}[(n*{dims[large]}+{row})*{C}+c]=" + "+".join(factors) + ";"
            )
    for slot, width in outputs.items():
        if width != dims[large]:
            lines += [
                f"o{slot}[(n*{width}+{i})*{C}+c]=y{slot}_{i};" for i in range(width)
            ]
    pointers = ",".join(f"const T* p{i}" for i in range(count))
    strides = ",".join(f"I s{i}, I t{i}" for i in range(count))
    dests = ",".join(f"T* o{i}" for i in range(len(outputs)))
    scalar = "double" if dtype == torch.float64 else "float"
    return f"""using T={scalar}; using I=long long;
extern "C" __global__ void run({pointers},{strides},{dests},I N) {{
I nc=blockIdx.x*blockDim.x+threadIdx.x;
if(nc>=N*{C})return;
I n=nc/{C}; int c=nc%{C};
{"".join(lines)}
}}"""


@lru_cache(maxsize=1)
def bucket_kernel():
    try:
        import triton
    except ModuleNotFoundError:
        return None
    import triton.language as tl

    @triton.jit
    def contract_kernel(
        inputs,
        strides: tl.constexpr,
        rows,
        indices,
        weights,
        output,
        N,
        C: tl.constexpr,
        D: tl.constexpr,
        TERMS: tl.constexpr,
        K: tl.constexpr,
        B: tl.constexpr,
        TRANSPOSE: tl.constexpr,
    ):
        nc = tl.program_id(1 if TRANSPOSE else 0) * B + tl.arange(0, B)
        row = tl.program_id(0 if TRANSPOSE else 1)
        ks = tl.arange(0, K)
        left = tl.load(indices + (row * K + ks) * 2)
        right = tl.load(indices + (row * K + ks) * 2 + 1)
        w = tl.load(weights + row * K + ks)
        n, c = nc // C, nc % C
        total = tl.full((K, B), 0, w.dtype)
        for term in tl.static_range(len(TERMS)):
            av = tl.load(
                inputs[TERMS[term][0]]
                + n[None, :] * strides[TERMS[term][0]][0]
                + (left[:, None] * C + c[None, :]) * strides[TERMS[term][0]][1],
                nc[None, :] < N * C,
                0,
            )
            bv = tl.load(
                inputs[TERMS[term][1]]
                + n[None, :] * strides[TERMS[term][1]][0]
                + (right[:, None] * C + c[None, :]) * strides[TERMS[term][1]][1],
                nc[None, :] < N * C,
                0,
            )
            total += w[:, None] * (av * bv)
        result = tl.sum(total, axis=0)
        dest = tl.load(rows + row)
        tl.store(output + (n * D + dest) * C + c, result, nc < N * C)

    return contract_kernel


@lru_cache(maxsize=128)
def tables(metadata, role, device, dtype):
    _, dims, entries = parse_metadata(metadata)
    assert len(dims) == 3
    grouped = [[] for _ in range(dims[role])]
    for indices, coefficient in entries:
        grouped[indices[role]].append(
            (tuple(indices[k] for k in range(3) if k != role), coefficient)
        )
    buckets = defaultdict(list)
    for i, row in enumerate(grouped):
        buckets[1 << (max(1, len(row)) - 1).bit_length()].append(i)
    result = []
    for k, rows in buckets.items():
        indices = np.zeros((len(rows), k, 2), dtype=np.int32)
        weights = np.zeros((len(rows), k), dtype=np.float64)
        for j, row in enumerate(rows):
            for m, (index, value) in enumerate(grouped[row]):
                indices[j, m] = index
                weights[j, m] = value
        result.append(
            (
                k,
                torch.tensor(rows, device=device, dtype=torch.int32),
                torch.from_numpy(indices).to(device),
                torch.from_numpy(weights).to(device=device, dtype=dtype),
            )
        )
    return tuple(result)


@torch.library.custom_op(
    "eqx_oam_xl::recursive_product", mutates_args=(), device_types="cuda"
)
def recursive_product(
    metadata: str, program: str, operands: list[torch.Tensor]
) -> list[torch.Tensor]:
    if not operands[0].shape[0]:
        return channel_product_outputs(metadata, program, operands)
    if operands[0].dtype not in (torch.float32, torch.float64):
        raise TypeError("Ordered contraction requires FP32 or FP64 inputs")
    channels, dims, _ = parse_metadata(metadata)
    resident = sorted(dims)[1] <= 26 < max(dims)
    if not resident:
        kernel = bucket_kernel()
        if kernel is None:
            from .product import run_product

            return run_product(metadata, program, operands)
    outputs = channel_product_outputs(metadata, program, operands)
    if resident:
        programs = defaultdict(list)
        for mapping, role, slot, required in parse_metadata(program):
            programs[slot].append((mapping, role, 0, required))
        for slot, terms in programs.items():
            code = resident_source(
                metadata, repr(tuple(terms)), operands[0].dtype, len(operands)
            )
            kernel = kernels([code], operands[0].device)[code]
            args = [value.data_ptr() for value in operands]
            args += [stride for value in operands for stride in value.stride()]
            args += [outputs[slot].data_ptr(), operands[0].shape[0]]
            count = operands[0].shape[0] * channels
            runtime().launch(
                [(kernel, args, (count + 63) // 64, 1, 64, 0)],
                torch.cuda.current_stream(operands[0].device).cuda_stream,
            )
        return outputs
    groups = defaultdict(list)
    for mapping, role, slot, required in parse_metadata(program):
        groups[slot, role].append(tuple(mapping[k] for k in range(3) if k != role))
    assert len(groups) == len(outputs)
    for (slot, role), terms in groups.items():
        for k, rows, indices, weights in tables(
            metadata, role, operands[0].device, operands[0].dtype
        ):
            b = 1024 if k <= 4 else (512 if k <= 16 else 32)
            grid = (len(rows), (operands[0].shape[0] * channels + b - 1) // b)
            kernel[grid](
                tuple(operands),
                tuple(v.stride() for v in operands),
                rows,
                indices,
                weights,
                outputs[slot],
                operands[0].shape[0],
                channels,
                dims[role],
                tuple(terms),
                k,
                b,
                True,
                num_warps=4,
            )
    return outputs


recursive_product.register_fake(channel_product_outputs)


def setup_context(ctx, inputs, output):
    ctx.kernel_metadata, program, operands = inputs
    ctx.program = parse_metadata(program)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*operands)


def backward(ctx, grad_outputs):
    operands = list(ctx.saved_tensors)
    values, cotangents = list(operands), {}
    for slot, grad in enumerate(grad_outputs):
        if grad is not None:
            cotangents[slot] = len(values)
            values.append(grad)
    terms, destinations = [], {}
    for mapping, output, slot, required in ctx.program:
        if slot not in cotangents:
            continue
        replacement = list(mapping)
        replacement[output] = cotangents[slot]
        for role, index in enumerate(mapping):
            if role != output and ctx.needs_input_grad[2][index]:
                destination = destinations.setdefault(index, len(destinations))
                terms.append(
                    (tuple(replacement), role, destination, required | (1 << output))
                )
    gradients = [None] * len(operands)
    if terms:
        results = recursive_product(ctx.kernel_metadata, repr(tuple(terms)), values)
        for index, slot in destinations.items():
            gradients[index] = results[slot]
    return None, None, gradients


recursive_product.register_autograd(backward, setup_context=setup_context)
