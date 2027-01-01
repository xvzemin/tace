"""Generate sparse CG contractions with shared factors and local reductions."""

from ..codegen import HEADER, contraction_source

ACCUMULATION = r"""
__device__ __forceinline__ void accumulate(T value, T& sum, T& correction) {
    const T next = sum + value;
    correction += fabs(sum) >= fabs(value)
        ? (sum - next) + value : (value - next) + sum;
    sum = next;
}
"""


def angular_source(path, mapping, dimensions, shared, roles, cache, lines):
    """Reuse contractions across paths and transposed multilinear terms."""
    start, attr, end, mul1, mul2, dim1, dim2, dim_out, _, _, cg = path

    def load(role, column, channel):
        pointer = mapping[role]
        row = {0: "source_node", 3: "edge", 4: "target_node"}[role]
        if role == 3 and shared[pointer]:
            row = "0"
        key = pointer, row, column, channel
        if key not in cache:
            name = f"v{len(cache)}"
            value = (
                f"p{pointer}[({row}) * {dimensions[pointer]} + {column} + {channel}]"
            )
            lines.append(f"const T {name} = active ? {value} : T(0);")
            cache[key] = name
        return cache[key]

    needed = set(roles) & {0, 3, 4}
    weight_role = None
    if 1 in roles:
        widths = {0: dim1, 3: dim2, 4: dim_out}
        weight_role = min(needed or widths, key=widths.__getitem__)
        needed.add(weight_role)
    values = {}
    for v in range(mul2):
        for role, dim in ((0, dim1), (3, dim2), (4, dim_out)):
            if role not in needed:
                continue
            # The missing operand must not prevent reuse of an identical
            # contraction with a different destination or cotangent.
            inputs = tuple(
                (i, mapping[i], offset, width)
                for i, offset, width in (
                    (0, start, mul1),
                    (3, attr, mul2),
                    (4, end, mul1),
                )
                if i != role
            )
            for m in range(dim):
                key = ("angular", inputs, 0 if role == 3 else v, role, m, cg)
                if key not in cache:
                    terms = []
                    for a, b, c, coefficient in cg:
                        if {0: a, 3: b, 4: c}[role] != m:
                            continue
                        x = load(0, start + a * mul1, "u") if role != 0 else None
                        y = load(3, attr + b * mul2, str(v)) if role != 3 else None
                        z = load(4, end + c * mul1, "u") if role != 4 else None
                        if role in (0, 3) and {0, 3} <= needed:
                            coefficient_key = "coefficient", coefficient, z
                            if coefficient_key not in cache:
                                name = f"v{len(cache)}"
                                lines.append(
                                    f"const T {name} = T({coefficient:.17g}) * {z};"
                                )
                                cache[coefficient_key] = name
                            terms.append(
                                (cache[coefficient_key], y if role == 0 else x)
                            )
                        else:
                            terms.append(
                                (
                                    coefficient,
                                    tuple(t for t in (x, y, z) if t is not None),
                                )
                            )
                    if role in (0, 3) and {0, 3} <= needed:
                        name = f"v{len(cache)}"
                        lines.append(f"T {name} = 0;")
                        for coefficient, term in terms:
                            lines.append(
                                f"{name} = fma({coefficient}, {term}, {name});"
                            )
                    else:
                        name = contraction_source(terms, cache, lines)
                    cache[key] = name
                values[v, role, m] = cache[key]
        if weight_role is not None:
            role = weight_role
            offset, width, channel = {
                0: (start, mul1, "u"),
                3: (attr, mul2, str(v)),
                4: (end, mul1, "u"),
            }[role]
            terms = tuple(
                (values[v, role, m], load(role, offset + m * width, channel))
                for m in range({0: dim1, 3: dim2, 4: dim_out}[role])
            )
            key = "weight", terms
            if key not in cache:
                name = f"v{len(cache)}"
                lines.append(f"T {name} = 0;")
                for a, b in terms:
                    lines.append(f"{name} = fma({a}, {b}, {name});")
                cache[key] = name
            values[v, 1, 0] = cache[key]
    return values


def convolution_source(
    paths,
    program,
    dimensions,
    shared,
    dtype,
    owner,
    outputs,
    initialize=(),
    function=None,
    atomic_weights=(),
    normalization=None,
    use_generators=False,
    angular_derivatives=False,
    direction_offset=0,
    indexed=True,
    paired=False,
    input_order=False,
):
    """Emit a path tile, accumulating shared destinations before global writes."""
    mul = paths[0][3]
    compensated = dtype == "float"
    concurrent = function is not None
    args = [f"const T* p{i}" for i in range(len(dimensions))]
    args += [f"T* g{i}" for i in range(outputs)]
    if paired:
        args.append("const int64_t* pair")

    def weight_rows(shared_row):
        if not paired or paired == 1:
            return ("0" if shared_row else "pair[edge]" if paired else "edge",)
        return tuple(f"pair[{i} * edges + edge]" for i in range(paired))

    args += [
        "const int64_t* source",
        "const int64_t* target",
        "const int64_t* order",
        "int64_t edges",
        "int64_t tasks",
        "int row_size",
    ]
    if concurrent:
        args.extend(("int64_t tile", "int channel"))
    declaration = (
        "__device__ __forceinline__" if concurrent else 'extern "C" __global__'
    )
    tile = "tile" if concurrent else "int64_t(blockIdx.x)"
    lines = [
        "" if concurrent else HEADER.replace("SCALAR", dtype) + ACCUMULATION,
        f"{declaration} void {function or 'run'}(" + ", ".join(args) + ") {",
        "const int lane = threadIdx.x % 32;",
        f"const int u = {'channel' if concurrent else 'int(blockIdx.y)'} * 32 + lane;",
        f"const bool active = u < {mul};",
        f"const int64_t task = {tile} * (blockDim.x / 32) + threadIdx.x / 32;",
        "if (task >= tasks) return;",
    ]
    node_terms, edge_terms, weight_terms = {}, {}, {}
    cache, body = {}, []
    for mapping, weighted_only, pairs in program:
        needed = {role for role, _ in pairs}
        for path in paths:
            start, attr, end, _, mul2, dim1, dim2, dim_out, weight, factor, _ = path
            if weight < 0 and (weighted_only or needed == {1}):
                continue
            angular = angular_source
            if normalization is not None:
                from .harmonics import angular_source as angular
            values = angular(
                path,
                mapping,
                dimensions,
                shared,
                needed if weight >= 0 else needed - {1},
                cache,
                body,
                *(
                    ()
                    if normalization is None
                    else (
                        normalization,
                        use_generators,
                        angular_derivatives,
                        direction_offset,
                    )
                ),
            )
            for v in range(mul2):
                w = f"T({factor:.17g})"
                if needed - {1, 2} and weight >= 0:
                    pointer = mapping[1]
                    key = "radial", pointer, weight, mul2, v, factor
                    if key not in cache:
                        name = f"v{len(cache)}"
                        rows = weight_rows(shared[pointer])
                        reads = " + ".join(
                            f"p{pointer}[{row} * {dimensions[pointer]} + {weight} + u * {mul2} + {v}]"
                            for row in rows
                        )
                        if len(rows) > 1:
                            reads = "(" + reads + ")"
                        body.append(
                            f"const T {name} = active ? T({factor:.17g}) * {reads} : T(0);"
                        )
                        cache[key] = name
                    w = cache[key]
                for role, slot in pairs:
                    pointer = mapping[role]
                    if role in (0, 4):
                        offset, dim = (start, dim1) if role == 0 else (end, dim_out)
                        for m in range(dim):
                            if (v, role, m) not in values:
                                continue
                            key = slot, role, dimensions[pointer], offset + m * mul
                            node_terms.setdefault(key, []).append(
                                (w, values[v, role, m])
                            )
                    elif role == 3:
                        for m in range(dim2 if normalization is None else 1):
                            key = (
                                slot,
                                dimensions[pointer],
                                attr + m * mul2 + v,
                                shared[pointer],
                            )
                            edge_terms.setdefault(key, []).append(
                                (w, values[v, role, m])
                            )
                    elif role >= 6:
                        for m in range(3):
                            key = slot, dimensions[pointer], m, shared[pointer]
                            edge_terms.setdefault(key, []).append(
                                (w, values[v, role, m])
                            )
                    elif role == 1 and weight >= 0:
                        key = (
                            slot,
                            dimensions[pointer],
                            weight,
                            mul2,
                            v,
                            shared[pointer],
                        )
                        weight_terms.setdefault(key, []).append(
                            (f"T({factor:.17g})", values[v, 1, 0])
                        )

    if "transverse_adjoints" in cache:
        from ..o2_o3.transverse import coupling_adjoint_source

        pending, groups = cache["transverse_adjoints"], {}
        for key, terms in edge_terms.items():
            remaining = []
            slot, width, column, shared_output = key
            for weight, value in terms:
                if value not in pending:
                    remaining.append((weight, value))
                    continue
                request, axis = pending[value]
                if axis == 0:
                    group = slot, width, shared_output, request[3]
                    groups.setdefault(group, []).append((*request, weight))
            edge_terms[key] = remaining
        for (slot, width, shared_output, _), requests in groups.items():
            gradient = coupling_adjoint_source(requests, cache, body)
            for column, value in enumerate(gradient):
                key = slot, width, column, shared_output
                edge_terms[key].append(("T(1)", value))
        groups = {}
        for key, terms in node_terms.items():
            remaining = []
            slot, role, width, column = key
            for weight, value in terms:
                if value not in pending:
                    remaining.append((weight, value))
                    continue
                request, axis = pending[value]
                if axis == 0:
                    group = slot, role, width, column, request[3:5]
                    groups.setdefault(group, []).append((*request, weight))
            node_terms[key] = remaining
        for (slot, role, width, offset, _), requests in groups.items():
            gradient = coupling_adjoint_source(
                requests, cache, body, feature_adjoint=True
            )
            for column, value in enumerate(gradient):
                key = slot, role, width, offset + column * mul
                node_terms[key].append(("T(1)", value))

    # A shared radial row has one gradient per channel, not one per edge.
    # Accumulate across the warp's entire edge tile before the global reduction.
    reduce_weights = owner >= 0 and not paired
    if owner >= 0:
        for i, key in enumerate(weight_terms):
            if reduce_weights and key[-1]:
                lines.append(f"T dw{i} = 0;")
        index = "source" if owner == 0 else "target"
        first, last, edge = (
            ("begin", "end", "position")
            if input_order
            else ("order[begin]", "order[end]", "order[position]")
        )
        lines += [
            "const int64_t stop = min((task + 1) * row_size, edges);",
            "int64_t end = task * row_size;",
            "while (end < stop) {",
            "const int64_t begin = end;",
            f"const int64_t node = {index}[{first}];",
            f"do {{ ++end; }} while (end < stop && {index}[{last}] == node);",
        ]
        if not input_order:
            lines.append(
                f"const bool exclusive = (begin == 0 || {index}[order[begin - 1]] != node) && (end == edges || {index}[order[end]] != node);"
            )
        lines += [
            f"T sum{i} = 0" + (f", correction{i} = 0;" if compensated else ";")
            for i, (_, role, _, _) in enumerate(node_terms)
            if role == (0 if owner == 0 else 4)
        ]
        lines += [
            "for (int64_t position = begin; position < end; ++position) {",
            f"const int64_t edge = {edge};",
        ]
    else:
        lines += ["const int64_t edge = task;"]
    lines += [
        f"const int64_t source_node = {'source[edge]' if indexed else 'edge'};",
        f"const int64_t target_node = {'target[edge]' if indexed else 'edge'};",
    ]
    lines.extend(body)

    for i, ((slot, role, dim, offset), terms) in enumerate(node_terms.items()):
        name = f"sum{i}"
        reduced = owner >= 0 and role == (0 if owner == 0 else 4)
        if not reduced:
            lines.append(f"T {name} = 0;")
        if reduced and compensated:
            lines.append("{ T value = 0;")
            for a, b in terms:
                lines.append(f"value = fma({a}, {b}, value);")
            lines.append(f"accumulate(value, {name}, correction{i}); }}")
        else:
            for a, b in terms:
                lines.append(f"{name} = fma({a}, {b}, {name});")
        if not reduced:
            row = "source_node" if role == 0 else "target_node"
            lines.append(
                f"if (active) atomicAdd(g{slot} + {row} * {dim} + {offset} + u, {name});"
            )
    for (slot, dim, offset, is_shared), terms in edge_terms.items():
        lines += ["{ T value = 0;"]
        for a, b in terms:
            lines.append(f"value = fma({a}, {b}, value);")
        lines.append("value = warp_sum(value);")
        lines.append(
            f"if (lane == 0) atomicAdd(g{slot} + {'0' if is_shared else 'edge'} * {dim} + {offset}, value); }}"
        )
    for i, (key, terms) in enumerate(weight_terms.items()):
        slot, dim, offset, mul2, v, is_shared = key
        if reduce_weights and is_shared:
            for a, b in terms:
                lines.append(f"dw{i} = fma({a}, {b}, dw{i});")
            continue
        lines += ["{ T value = 0;"]
        for a, b in terms:
            lines.append(f"value = fma({a}, {b}, value);")
        for row in weight_rows(is_shared):
            address = f"g{slot}[{row} * {dim} + {offset} + u * {mul2} + {v}]"
            if paired or is_shared or slot in atomic_weights:
                lines.append(f"if (active) atomicAdd(&{address}, value);")
            else:
                lines.append(
                    f"if (active) {address} {'=' if slot in initialize else '+='} value;"
                )
        lines.append("}")
    if owner >= 0:
        lines.append("}")
        for i, ((slot, role, dim, offset), _) in enumerate(node_terms.items()):
            if role != (0 if owner == 0 else 4):
                continue
            if compensated:
                lines.append(f"sum{i} += correction{i};")
            address = f"g{slot}[node * {dim} + {offset} + u]"
            # A receiver can occur in several disjoint runs in the original order.
            if (
                input_order
                or concurrent
                or any(
                    other_slot == slot and other_role != role
                    for other_slot, other_role, _, _ in node_terms
                )
            ):
                lines.append(f"if (active) atomicAdd(&{address}, sum{i});")
            else:
                lines.append(
                    f"if (active) {{ if (exclusive) {address} += sum{i}; else atomicAdd(&{address}, sum{i}); }}"
                )
        lines.append("}")
        for i, (slot, _, offset, mul2, v, is_shared) in enumerate(weight_terms):
            if reduce_weights and is_shared:
                lines.append(
                    f"if (active) atomicAdd(g{slot}+{offset}+u*{mul2}+{v}, dw{i});"
                )
    lines.append("}")
    return "\n".join(lines)


def fused_source(
    phases,
    dimensions,
    shared,
    dtype,
    outputs,
    initialize,
    normalization=None,
    use_generators=False,
    angular_derivatives=False,
    direction_offset=0,
    indexed=True,
    paired=False,
    input_order=False,
):
    """Execute independent path tiles in one grid with shared launch operands."""
    header = HEADER.replace("SCALAR", dtype) + ACCUMULATION
    args = [f"const T* p{i}" for i in range(len(dimensions))]
    args += [f"T* g{i}" for i in range(outputs)]
    names = [f"p{i}" for i in range(len(dimensions))] + [
        f"g{i}" for i in range(outputs)
    ]
    if paired:
        args.append("const int64_t* pair")
        names.append("pair")
    writers = {}
    for i, (paths, program, _) in enumerate(phases):
        for _, _, pairs in program:
            for role, slot in pairs:
                if role == 1:
                    for path in paths:
                        if path[8] >= 0:
                            writers.setdefault((slot, path[8]), set()).add(i)
    atomic_weights = {slot for (slot, _), owners in writers.items() if len(owners) > 1}
    body = [header]
    for i, (paths, program, owner) in enumerate(phases):
        body.append(
            convolution_source(
                paths,
                program,
                dimensions,
                shared,
                dtype,
                owner,
                outputs,
                initialize,
                f"phase{i}",
                atomic_weights,
                normalization,
                use_generators,
                angular_derivatives,
                direction_offset,
                indexed,
                paired,
                input_order,
            )
        )
    args += [
        "const int64_t* source",
        "const int64_t* target",
        "const int64_t* source_order",
        "const int64_t* target_order",
        "int64_t edges",
        "int row_size",
    ]
    body += [
        'extern "C" __global__ void run(' + ", ".join(args) + ") {",
        "int64_t first = 0;",
    ]
    # Equal channel widths retain a rectangular grid. Unequal widths use
    # only their own channel tiles, without padding to the largest phase.
    uniform = len({(paths[0][3] + 31) // 32 for paths, _, _ in phases}) == 1
    layouts = [
        (owner >= 0, 1 if uniform else (paths[0][3] + 31) // 32)
        for paths, _, owner in phases
    ]
    for grouped, channels in dict.fromkeys(layouts):
        indices = [
            i for i, layout in enumerate(layouts) if layout == (grouped, channels)
        ]
        rows = "row_size" if grouped else "1"
        tiles = len(indices) * channels
        channel = (
            "int(blockIdx.y)"
            if uniform
            else f"((int64_t(blockIdx.x) - first) / {len(indices)}) % {channels}"
        )
        body += [
            "{",
            f"const int64_t tasks = (edges + {rows} - 1) / {rows};",
            "const int64_t blocks = (tasks + blockDim.x / 32 - 1) / (blockDim.x / 32);",
            f"if (int64_t(blockIdx.x) < first + blocks * {tiles}) {{",
            f"const int64_t tile = (int64_t(blockIdx.x) - first) / {tiles};",
            f"const int channel = {channel};",
            f"switch ((int64_t(blockIdx.x) - first) % {len(indices)}) {{",
        ]
        for local, i in enumerate(indices):
            owner = phases[i][2]
            order = (
                "source_order"
                if owner == 0
                else "target_order"
                if owner == 1
                else "nullptr"
            )
            body.append(
                f"case {local}: phase{i}({', '.join(names)}, source, target, {order}, edges, tasks, {rows}, tile, channel); break;"
            )
        body += ["}", "return; }", f"first += blocks * {tiles}; }}"]
    body.append("}")
    return "\n".join(body)
