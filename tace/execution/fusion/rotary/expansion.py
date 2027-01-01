################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Local rotary-attention edge expansion and its input derivatives."""

from collections import defaultdict
from functools import lru_cache, partial

import torch

from equivariantx.ops.common.cuda.execution import execution_plan
from equivariantx.ops.common.cuda.pointwise import real_source
from equivariantx.ops.common.cuda.runtime import kernels, runtime
from equivariantx.utils.program import Program

from .frame import (
    ATTENTION_SEEDS,
    ENDPOINT_MATRIX,
    OUTPUT_FRAME,
    endpoint_adjoint,
    endpoint_matrix_adjoint,
    lower_output,
    node_head_dot,
    output_frame,
    rotated_attention_seeds,
    scatter_frame,
)
from .layout import (
    MIN_ORDER_EDGES,
    ORDER_PULLBACK,
    PairedFrameTile,
    order_frames,
    order_slices,
    paired_layout,
    paired_tile,
)
from .score import score_roles


@lru_cache(maxsize=16)
def lower_expansion(base, saved):
    """Return the frozen expansion program for supported hidden and coefficient layouts."""
    nodes = base[0]
    _, coefficient, hidden = saved
    products = [
        i
        for i, (op, _, args, data) in enumerate(nodes)
        if op == "product"
        and len(args) == 6
        and args[:2] == (hidden, hidden)
        and data[1:] == (5, 0)
    ]
    if len(products) != 1:
        return None
    i = products[0]
    _, size, args, (metadata, _, _) = nodes[i]
    if metadata[:2] != (32, (110, 110, 20, 95, 5, 45)):
        return None
    program = Program(nodes)
    scales = []
    for arg, raw in zip(
        args[2:5],
        (program.slice(hidden, 0, 640), coefficient, program.slice(hidden, 640, 160)),
        strict=True,
    ):
        op, _, values, _ = nodes[arg]
        if op != "mul":
            return None
        constants = [k for k in values if nodes[k][0] == "constant"]
        if len(constants) != 1:
            return None
        scale = nodes[constants[0]][3]
        if program.scale(program.unary("silu", raw), scale) != arg:
            return None
        scales.append(scale)
    # Program.adjoint uses the widths to construct the two input adjoints.
    # Only ExpansionTile interprets this private, nonlinear product record.
    description = (
        32,
        (110, 95, 45),
        ("frozen_expansion", metadata, hidden, coefficient, tuple(scales)),
    )
    rows = list(nodes)
    rows[i] = ("product", size, (hidden, coefficient, args[5]), (description, 2, 0))
    return (lower_output(tuple(rows), base[2]), *base[1:])


@lru_cache(maxsize=16)
def outputs(metadata, scales, reverse):
    rows = metadata[2]
    terms = defaultdict(list)

    def factor(role, group):
        if role < 2:
            return f"h[{32 * group}]"
        if role == 2:
            return f"act(h[{32 * group}],Real({scales[0]:.17e}))"
        if role == 3:
            return f"act(w[{32 * group}],Real({scales[1]:.17e}))"
        if role == 4:
            return f"act(h[{32 * (20 + group)}],Real({scales[2]:.17e}))"
        return f"dy[{32 * group}]"

    for indices, weight in rows:
        if (
            len(indices) != 6
            or not 0 <= indices[-1] < 45
            or any(k < -1 or k >= width for k, width in zip(indices, metadata[1]))
        ):
            raise ValueError("Invalid path index in the frozen edge expansion.")
        for role in range(5) if reverse else (5,):
            group = indices[role]
            if group < 0:
                continue
            if role == 3:
                group += 110
            elif role == 4:
                group += 20
            factors = [
                factor(i, k) for i, k in enumerate(indices) if i != role and k >= 0
            ]
            if weight != 1:
                factors.append(f"(Real({float(weight):.17e}))")
            terms[group].append((role, "*".join(factors) or "1.f"))
    cases = []
    for group in range(205 if reverse else 45):
        direct, chain = [], []
        for role, product in terms[group]:
            (chain if reverse and role in (2, 4) else direct).append(product)
        value = " + ".join(direct) or "Real(0)"
        if chain:
            scale = scales[0] if group < 20 else scales[2]
            value = f"({value})+grad(h[{group * 32}],Real({scale:.17e}))*({' + '.join(chain)})"
        if reverse and group >= 110:
            k = (group - 110) * 32
            dest = f"dc[{k}]"
            value = f"grad(w[{k}],Real({scales[1]:.17e}))*({value})"
        else:
            dest = f"{'dh' if reverse else 'z'}[{group * 32}]"
        cases.append((dest, value))
    return cases


def channel_copies(metadata):
    """Return the number of identical interleaved 32-channel path blocks."""
    lanes = [[] for _ in range(5)]
    for indices, weight in metadata[2]:
        lane = indices[-1] % 5
        if any(i >= 0 and i % 5 != lane for i in indices):
            return 1
        lanes[lane].append((tuple(i - lane if i >= 0 else i for i in indices), weight))
    return 5 if all(lane == lanes[0] for lane in lanes[1:]) else 1


@lru_cache(maxsize=16)
def source(metadata, scales, reverse):
    terms = outputs(metadata, scales, reverse)
    copies = channel_copies(metadata)
    if copies == 5:
        # One lane evaluates all its paths, reusing inputs across outputs and adjoints.
        body = "".join(f"{dest}={value};" for dest, value in terms[::copies])
        channel = "threadIdx.x"
        threads = 32 * copies
    else:
        cases = "".join(
            f"case {i}: {dest}={value};break;" for i, (dest, value) in enumerate(terms)
        )
        body = f"for(int i=threadIdx.x/32;i<{len(terms)};i+=blockDim.x/32){{switch(i){{{cases}}}}}"
        channel = "threadIdx.x%32"
        threads = 256
    parameters = "const Real *dy, Real *dh, Real *dc" if reverse else "Real *z"
    offsets = (
        "dy+=edge*1440+c;dh+=edge*3520+c;dc+=edge*3040+c;"
        if reverse
        else "z+=edge*1440+c;"
    )
    code = f"""
    __device__ __forceinline__ Real act(Real x,Real a){{return a*(x/(1.f+exp(-x)));}}
    __device__ __forceinline__ Real grad(Real x,Real a){{Real s=1.f/(1.f+exp(-x));return a*(s+x*s*(1.f-s));}}
    extern "C" __global__ void run(const Real *__restrict__ h,const Real *__restrict__ w,{parameters}){{
        long long edge=blockIdx.x; int c={channel};
        h+=edge*3520+c; w+=edge*3040+c; {offsets}
        {body}
    }}"""
    return code, threads


@lru_cache(maxsize=16)
def dual_source(metadata, scales):
    terms = outputs(metadata, scales, True) + outputs(metadata, scales, False)
    cases = "".join(
        f"case {i}: {dest}=tangent({value}); break;"
        for i, (dest, value) in enumerate(terms)
    )
    return (
        """
    struct Dual {
        Real x, d;
        __device__ Dual(Real x=0.f, Real d=0.f):x(x),d(d){}
    };
    __device__ __forceinline__ Dual operator+(Dual a,Dual b){return {a.x+b.x,a.d+b.d};}
    __device__ __forceinline__ Dual operator*(Dual a,Dual b){return {a.x*b.x,a.x*b.d+a.d*b.x};}
    __device__ __forceinline__ Real tangent(Dual a){return a.d;}
    __device__ __forceinline__ Dual act(Dual a,Real k){
        Real s=1.f/(1.f+exp(-a.x)),g=s*(1.f-s);
        return {k*(a.x*s),k*(s+a.x*g)*a.d};
    }
    __device__ __forceinline__ Dual grad(Dual a,Real k){
        Real s=1.f/(1.f+exp(-a.x)),g=s*(1.f-s);
        return {k*(s+a.x*g),k*g*(2.f+a.x*(1.f-2.f*s))*a.d};
    }
    struct View {
        const Real *x,*d;
        __device__ Dual operator[](int i) const {return {x[i],d ? d[i] : 0.f};}
    };
    extern "C" __global__ void run(const Real* hx,const Real* cx,const Real* y,
        const Real* vh,const Real* vc,Real* dh,Real* dc,Real* z){
        long long e=blockIdx.x; int c=threadIdx.x%32;
        View h={hx+e*3520+c,vh+e*3520+c}, w={cx+e*3040+c,vc+e*3040+c}, dy={y+e*1440+c,nullptr};
        dh+=e*3520+c; dc+=e*3040+c; z+=e*1440+c;
        for(int i=threadIdx.x/32;i<250;i+=blockDim.x/32){switch(i){
    """
        + cases
        + "}}}"
    )


def expansion_dual(metadata, scales, hidden, coefficient, grad, vh, vc):
    """Return the two input Hessian-vector products and the output tangent."""
    rows = hidden.shape[0]
    tensors = (hidden, coefficient, grad, vh, vc)
    if hidden.dtype not in (torch.float32, torch.float64) or any(
        t.dtype != hidden.dtype or t.device != hidden.device or t.shape != (rows, n)
        for t, n in zip(tensors, (3520, 3040, 1440, 3520, 3040), strict=True)
    ):
        raise ValueError(
            "Expected FP32/FP64 edge-expansion inputs with matching edge counts."
        )
    tensors = [t.contiguous() for t in tensors]
    result = tuple(torch.empty_like(t) for t in tensors[:3])
    if rows:
        code = dual_source(metadata, scales)
        code = real_source(code, hidden.dtype)
        kernel = kernels((code,), hidden.device)[code]
        runtime().launch(
            [(kernel, [t.data_ptr() for t in (*tensors, *result)], rows, 1, 256, 0)],
            torch.cuda.current_stream(hidden.device).cuda_stream,
        )
    return result


def reference_expansion(metadata, scales, hidden, coefficient):
    """Evaluate the independent local products with differentiable PyTorch operations."""
    h = hidden.reshape(-1, 110, 32)
    silu = torch.nn.functional.silu
    operands = (
        h,
        h,
        silu(h[:, :20]) * scales[0],
        silu(coefficient.reshape(-1, 95, 32)) * scales[1],
        silu(h[:, 20:25]) * scales[2],
    )
    rows = metadata[2]
    if not rows:
        return (
            hidden.sum(1, keepdim=True) * 0 + coefficient.sum(1, keepdim=True) * 0
        ).expand(-1, 1440)
    indices = torch.tensor([idx for idx, _ in rows], device=h.device)
    terms = h.new_tensor([w for _, w in rows]).reshape(1, -1, 1)
    for i, value in enumerate(operands):
        ids = indices[:, i]
        terms = terms * torch.where(
            ids[None, :, None] >= 0, value.index_select(1, ids.clamp_min(0)), 1
        )
    return (
        h.new_zeros((len(h), 45, 32))
        .index_add(1, indices[:, 5], terms)
        .reshape(-1, 1440)
    )


def expansion(metadata, scales, hidden, coefficient, grad=None):
    """Evaluate the FP32/FP64 expansion or its hidden- and coefficient-input adjoints."""
    rows = hidden.shape[0]
    if (
        metadata[:2] != (32, (110, 110, 20, 95, 5, 45))
        or len(scales) != 3
        or not hidden.is_cuda
        or hidden.dtype not in (torch.float32, torch.float64)
        or hidden.shape != (rows, 3520)
        or coefficient.shape != (rows, 3040)
        or coefficient.dtype != hidden.dtype
        or coefficient.device != hidden.device
        or (
            grad is not None
            and (
                grad.shape != (rows, 1440)
                or grad.dtype != hidden.dtype
                or grad.device != hidden.device
            )
        )
    ):
        raise ValueError("Invalid input to the frozen FP32/FP64 edge expansion.")
    hidden, coefficient = hidden.contiguous(), coefficient.contiguous()
    reverse = grad is not None
    inputs = [hidden, coefficient]
    if reverse:
        inputs.append(grad.contiguous())
    outputs = (
        (torch.empty_like(hidden), torch.empty_like(coefficient))
        if reverse
        else (hidden.new_empty((hidden.size(0), 1440)),)
    )
    if hidden.size(0):
        code, threads = source(metadata, scales, reverse)
        code = real_source(code, hidden.dtype)
        kernel = kernels((code,), hidden.device)[code]
        runtime().launch(
            [
                (
                    kernel,
                    [x.data_ptr() for x in (*inputs, *outputs)],
                    hidden.size(0),
                    1,
                    threads,
                    0,
                )
            ],
            torch.cuda.current_stream(hidden.device).cuda_stream,
        )
    return outputs


class ExpansionTile(PairedFrameTile):
    """Evaluate one tile with a joint pullback through the frozen edge expansion."""

    def __init__(
        self,
        *args,
        roles,
        description,
        endpoint,
        matrix_endpoint,
        output_roles,
        seed_roots,
        orders,
        radial_roots,
        pair_layout=None,
        score_layout=None,
    ):
        super().__init__(*args, pair_layout=pair_layout, score_layout=score_layout)
        self.roles = roles
        self.endpoint = endpoint
        self.matrix_endpoint = matrix_endpoint
        self.output_roles = output_roles
        self.seed_roots = seed_roots
        self.radial_roots = radial_roots
        self.orders = ()
        if (
            orders
            and self.pack_shared_matrices
            and self.end - self.begin >= MIN_ORDER_EDGES
        ):
            owner, _, slices = orders
            if self.uses["value", owner] == len(slices) and all(
                self.dependencies.get(("value", j)) == (("value", owner),)
                for j in slices
            ):
                self.orders = orders
        _, self.expansion, self.hidden, self.coefficient, self.scales = description[2]

    def expansion_input(self, i):
        op, _, _, data = self.nodes[i]
        if op == "input" and data[1] == "edge":
            # A single requested input adjoint still reads both saved primals.
            return self.inputs[data[0]].flatten(1)[self.begin : self.end]
        return self.value(i)

    def reduce_output(self, i, weight, output):
        if self.output_roles.get(i) != 2 or weight.shape[1] != 4:
            return False
        local, rotation, _ = self.nodes[i][2]
        scatter_frame(
            self.value(local), self.value(rotation), self.target, output, weight=weight
        )
        for child in self.dependencies["value", i]:
            self.release(*child)
        return True

    def reduce_owners(self, descriptions, destinations):
        root = self.endpoint
        if (
            root is None
            or self.uses["value", root] != 2
            or self.inputs[0].dtype not in (torch.float32, torch.float64)
            or self.source.dtype != torch.int64
            or self.target.dtype != torch.int64
            or torch.are_deterministic_algorithms_enabled()
        ):
            return descriptions
        slices = [(i, k) for i, slot, k in descriptions if slot == 0]
        if (
            len(slices) != 2
            or {k for _, k in slices} != {"source", "target"}
            or any(
                self.nodes[i] != ("slice", 1600, (root,), 1600 * (k == "target"))
                or self.uses["value", i] != 1
                for i, k in slices
            )
        ):
            return descriptions
        local, rotation, _ = self.nodes[root][2]
        scatter_frame(
            self.value(local),
            self.value(rotation),
            self.target,
            destinations[0],
            source=self.source,
        )
        for dep in self.dependencies["value", root]:
            self.release(*dep)
        for i, _ in slices:
            self.release("value", root)
            self.release("value", i)
        return tuple(entry for entry in descriptions if entry[1] != 0)

    def value(self, i, destination=None):
        if self.orders and i in self.orders[2]:
            owner, pair, slices = self.orders
            self.orders = ()
            if i not in self.values:
                if pair in self.values or owner in self.values:
                    return super().value(i, destination)
                weight = self.value(self.nodes[owner][2][1])
                results = order_frames(
                    self.inputs[0],
                    self.inputs[5][self.begin : self.end],
                    self.source,
                    self.target,
                    weight,
                )
                self.values.update(zip(slices, results))
                for dep in self.dependencies["value", owner]:
                    self.release(*dep)
                for _ in slices:
                    self.release("value", owner)
            out = self.values[i]
            return out if destination is None else destination.copy_(out)
        if i in self.radial_roots:
            if i not in self.values:
                _, _, _, w, *parts = self.nodes[i][2][:-1]
                results = order_frames(
                    self.inputs[0],
                    self.inputs[5][self.begin : self.end],
                    self.source,
                    self.target,
                    self.value(w),
                    tuple(self.value(j) for j in parts),
                )
                for root, k in self.radial_roots.items():
                    if ("value", root) in self.dependencies:
                        self.values[root] = results[k]
                        for dep in self.dependencies["value", root]:
                            self.release(*dep)
            out = self.values[i]
            return out if destination is None else destination.copy_(out)
        if i in self.seed_roots:
            if i not in self.values:
                ids = self.nodes[i][2][:-1]
                stats = [self.inputs[self.nodes[j][3][0]] for j in ids[4:]]
                key = ("node_head_dot", ids[4], ids[7])
                if key not in self.shared:
                    self.shared[key] = node_head_dot(stats[0], stats[3])
                results = rotated_attention_seeds(
                    tuple(self.value(j) for j in ids[:4])
                    + (self.shared[key], *stats[1:]),
                    self.target,
                )
                for root, k in self.seed_roots.items():
                    if ("value", root) in self.dependencies:
                        self.values[root] = results[k]
                        for child in self.dependencies["value", root]:
                            self.release(*child)
            return self.values[i]
        if i in self.output_roles:
            if i not in self.values:
                role = self.output_roles[i]
                x, w, g = self.nodes[i][2]
                a, b = (x, w) if role == 2 else (x, g) if role == 1 else (g, w)
                self.values[i] = output_frame(
                    self.value(a), self.value(b), role, destination
                )
                for child in self.dependencies["value", i]:
                    self.release(*child)
            return self.values[i]
        if i == self.endpoint or i == self.matrix_endpoint:
            if i not in self.values:
                x, w, *_ = self.nodes[i][2]
                if i == self.endpoint:
                    self.values[i] = endpoint_adjoint(
                        self.value(x), self.value(w), destination
                    )
                else:
                    self.values[i] = endpoint_matrix_adjoint(
                        self.inputs[0],
                        self.value(x),
                        self.source,
                        self.target,
                        destination,
                    )
                for child in self.dependencies["value", i]:
                    self.release(*child)
            return self.values[i]
        if i not in self.roles:
            return super().value(i, destination)
        if i not in self.values:
            hidden = self.expansion_input(self.hidden)
            coefficient = self.expansion_input(self.coefficient)
            role, other = self.roles[i]
            if role == 2:
                (self.values[i],) = expansion(
                    self.expansion, self.scales, hidden, coefficient
                )
                done = (i,)
            else:
                dy = self.value(self.nodes[i][2][2])
                grads = expansion(self.expansion, self.scales, hidden, coefficient, dy)
                self.values[i] = grads[role]
                done = [i]
                if other is not None and ("value", other) in self.dependencies:
                    self.values[other] = grads[1 - role]
                    done.append(other)
            for root in done:
                for child in self.dependencies["value", root]:
                    self.release(*child)
        return self.values[i]


def tile_factory(nodes):
    group = {
        i: (d[1], args[2], d[0])
        for i, (op, _, args, d) in enumerate(nodes)
        if op == "product" and d[0][2] and d[0][2][0] == "frozen_expansion"
    }
    if not group:
        return paired_tile(nodes)
    description = next(iter(group.values()))[2]
    if any(item[2] != description for item in group.values()):
        raise ValueError(
            "Expected a single frozen expansion per local attention layer."
        )
    gradients = {(role, seed): i for i, (role, seed, _) in group.items() if role != 2}
    roles = {
        i: (role, gradients.get((1 - role, seed)))
        for i, (role, seed, _) in group.items()
    }
    endpoint = next(
        (
            i
            for i, (op, _, _, d) in enumerate(nodes)
            if op == "product" and d[0][2] == ("frozen_endpoint_adjoint",)
        ),
        None,
    )
    layout = paired_layout(nodes)
    return partial(
        ExpansionTile,
        roles=roles,
        description=description,
        endpoint=endpoint,
        matrix_endpoint=next(
            (
                i
                for i, (op, _, _, d) in enumerate(nodes)
                if op == "product" and d[0] == ENDPOINT_MATRIX
            ),
            None,
        ),
        output_roles={
            i: d[1]
            for i, (op, _, _, d) in enumerate(nodes)
            if op == "product" and d[0] == OUTPUT_FRAME
        },
        seed_roots={
            i: d[0][2][1]
            for i, (op, _, _, d) in enumerate(nodes)
            if op == "product" and d[0][2] and d[0][2][0] == ATTENTION_SEEDS
        },
        orders=order_slices(nodes, layout),
        radial_roots={
            i: d[0][2][1]
            for i, (op, _, _, d) in enumerate(nodes)
            if op == "product" and d[0][2][:1] == (ORDER_PULLBACK,)
        },
        pair_layout=layout,
        score_layout=score_roles(nodes),
    )


@lru_cache(maxsize=32)
def adjoint_tile(metadata):
    return tile_factory(execution_plan(metadata)[0])
