"""Resource-aware sparse contractions with bounded radial matrix products."""

from collections import defaultdict, deque
from functools import lru_cache, partial

import torch

from .....utils.metadata import parse_metadata
from .....utils.outputs import o3_outputs
from ..radial import project
from ..runtime import KERNEL_DIGESTS, SOURCE_SIZE_LIMIT, kernels, runtime
from ..tuning import outputs_match, select_schedule, source_key
from .codegen import convolution_source, fused_source
from .projection import try_projection
from .segmented import try_segmented

CHUNK_SIZE = 131072
WORKSPACE_BYTES = 8 << 30
ROW_SIZE = 8
REGISTER_LIMIT = 160
PATH_BATCH_SIZE = 8


@lru_cache(maxsize=256)
def execution_plan(
    metadata,
    program,
    dimensions,
    shared,
    dtype,
    grouped,
    device,
    initialize,
    batch_paths=False,
    indexed=True,
    paired=False,
    input_order=False,
):
    """Group shared inputs and derivative factors using compiled resource usage."""
    paths, _, _, *geometry = parse_metadata(metadata)
    outputs = 1 + max(slot for _, _, pairs in program for _, slot in pairs)
    group_attrs = any(role == 3 for _, _, pairs in program for role, _ in pairs)
    transverse = bool(
        geometry
        and isinstance(geometry[0], tuple)
        and geometry[0][0] == "transverse"
        and len(geometry[0]) > 2
        and geometry[0][2] == "recurrence"
    )
    groups = defaultdict(list)
    for path in paths:
        key = (
            (path[3], path[0], path[7])
            if transverse
            else (path[3], path[1 if group_attrs else 0])
        )
        groups[key].append(path)
    pending = deque(
        (tuple(sorted(entries, key=lambda p: (p[1], p[2]))), program)
        for entries in groups.values()
    )
    cartesian = bool(
        geometry
        and isinstance(geometry[0], tuple)
        and geometry[0][0] in ("cartesian", "cartesian_symmetric")
    )
    if cartesian:
        from .....co3.conv.polynomials import ANGULAR_TILE_SIZE, FUSED_TILE_LIMIT

        # Cartesian angular tiles may share a weight column. Keep their live
        # accumulators separate; compatible tiles are fused into one grid below.
        pending = deque(
            (tile, terms)
            for entries, terms in pending
            for tile in (
                tuple(p for p in entries if max(p[5:8]) <= ANGULAR_TILE_SIZE),
                *((p,) for p in entries if max(p[5:8]) > ANGULAR_TILE_SIZE),
            )
            if tile
        )
    accepted = []
    scheduled = []
    while pending:
        candidates = []
        while pending:
            paths, terms = pending.popleft()
            paths = tuple(
                path
                for path in paths
                if path[8] >= 0
                or any(
                    not weighted and any(role != 1 for role, _ in pairs)
                    for _, weighted, pairs in terms
                )
            )
            if not paths:
                continue
            roles = {role for _, _, pairs in terms for role, _ in pairs}
            nodes = roles & {0, 4}
            owner = (1 if 4 in nodes else 0 if 0 in nodes else -1) if grouped else -1
            code = convolution_source(
                paths,
                terms,
                dimensions,
                shared,
                dtype,
                owner,
                outputs,
                initialize,
                normalization=geometry[0] if geometry else None,
                use_generators=geometry[1] if len(geometry) > 1 else False,
                angular_derivatives=geometry[2] if len(geometry) > 2 else False,
                direction_offset=geometry[3] if len(geometry) > 3 else 0,
                indexed=indexed,
                paired=paired,
                input_order=input_order,
            )
            # Bound compiler work before querying the kernel's register usage.
            if len(code) > SOURCE_SIZE_LIMIT:
                if len(terms) > 1:
                    half = len(terms) // 2
                    pending.extend(((paths, terms[:half]), (paths, terms[half:])))
                    continue
                if len(paths) > 1:
                    half = len(paths) // 2
                    pending.extend(((paths[:half], terms), (paths[half:], terms)))
                    continue
            candidates.append((code, paths, terms, owner))
        compiled = kernels([code for code, *_ in candidates], device)
        for code, paths, terms, owner in candidates:
            kernel = compiled[code]
            if kernel.local_bytes or kernel.registers > REGISTER_LIMIT:
                if len(terms) > 1:
                    half = len(terms) // 2
                    pending.extend(((paths, terms[:half]), (paths, terms[half:])))
                    continue
                if len(paths) > 1:
                    boundaries = [
                        i
                        for i in range(1, len(paths))
                        if paths[i - 1][7 if transverse else 1]
                        != paths[i][7 if transverse else 1]
                    ]
                    half = min(
                        boundaries or range(1, len(paths)),
                        key=lambda i: abs(2 * i - len(paths)),
                    )
                    pending.extend(((paths[:half], terms), (paths[half:], terms)))
                    continue
            threads = max(
                (64, 128, 256),
                key=lambda n: (n * kernel.active_blocks(n, 0), -abs(n - 128)),
            )
            accepted.append((kernel, paths[0][3], owner, threads))
            scheduled.append((paths, terms, owner))
    separate, accepted = accepted, []
    # Preserve each tile's resource usage and block size. A merged kernel
    # makes independent tiles share its largest register footprint.
    if not cartesian and not batch_paths:
        return tuple(separate)
    if cartesian:
        pending = deque(
            tuple(range(start, min(start + FUSED_TILE_LIMIT, len(scheduled))))
            for start in range(0, len(scheduled), FUSED_TILE_LIMIT)
        )
    else:
        groups = defaultdict(list)
        for i, ((paths, _, owner), (kernel, width, _, threads)) in enumerate(
            zip(scheduled, separate)
        ):
            key = width, paths[0][5], owner, (kernel.registers + 31) // 32, threads
            groups[key].append(i)
        pending = deque(
            tuple(indices[start : start + PATH_BATCH_SIZE])
            for indices in groups.values()
            for start in range(0, len(indices), PATH_BATCH_SIZE)
        )
    while pending:
        candidates = []
        while pending:
            indices = pending.popleft()
            if len(indices) == 1:
                accepted.append(separate[indices[0]])
                continue
            phases = tuple(scheduled[i] for i in indices)
            code = fused_source(
                phases,
                dimensions,
                shared,
                dtype,
                outputs,
                initialize,
                normalization=geometry[0] if geometry else None,
                use_generators=geometry[1] if len(geometry) > 1 else False,
                angular_derivatives=geometry[2] if len(geometry) > 2 else False,
                direction_offset=geometry[3] if len(geometry) > 3 else 0,
                indexed=indexed,
                paired=paired,
                input_order=input_order,
            )
            if len(code) > SOURCE_SIZE_LIMIT:
                half = len(indices) // 2
                pending.extend((indices[:half], indices[half:]))
                continue
            candidates.append((code, indices, phases))
        compiled = kernels([code for code, _, _ in candidates], device)
        for code, indices, phases in candidates:
            kernel = compiled[code]
            register_limit = (
                192
                if cartesian
                else min(
                    REGISTER_LIMIT, max(separate[i][0].registers for i in indices) + 16
                )
            )
            if kernel.local_bytes or kernel.registers > register_limit:
                half = len(indices) // 2
                pending.extend((indices[:half], indices[half:]))
                continue
            threads = max(
                (64, 128, 256),
                key=lambda n: (n * kernel.active_blocks(n, 0), -abs(n - 128)),
            )
            accepted.append(
                (
                    kernel,
                    max(paths[0][3] for paths, _, _ in phases),
                    tuple(
                        (owner, (paths[0][3] + 31) // 32) for paths, _, owner in phases
                    ),
                    threads,
                )
            )
    return tuple(accepted)


def contract_direct(
    metadata,
    source,
    target,
    calls,
    shared=None,
    initialize=(),
    batch_paths=False,
    pair_index=None,
    *,
    group_nodes=True,
    input_order=False,
):
    """Reduce angular terms on their owners, optionally retaining input edge order."""
    operands, results = [], []
    operand_ids, result_ids, program = {}, {}, []
    shared_values = {}
    for outputs, values, destinations, weighted in calls:
        mapping = []
        for i, value in enumerate(values):
            if id(value) not in operand_ids:
                operand_ids[id(value)] = len(operands)
                operands.append(value)
            pointer = operand_ids[id(value)]
            mapping.append(pointer)
            if shared is not None and i in (1, 3):
                shared_values[pointer] = shared[0 if i == 1 else 1]
        pairs = []
        for role, value in zip(outputs, destinations):
            if id(value) not in result_ids:
                result_ids[id(value)] = len(results)
                results.append(value)
            pairs.append((role, result_ids[id(value)]))
        program.append((tuple(mapping), weighted, tuple(pairs)))
    indexed = source is not None
    count = source.numel() if indexed else operands[program[0][0][0]].size(0)
    input_order = input_order and not torch.are_deterministic_algorithms_enabled()
    phases = execution_plan(
        metadata,
        tuple(program),
        tuple(value.size(1) for value in operands),
        tuple(
            shared_values.get(i, value.size(0) == 1) for i, value in enumerate(operands)
        ),
        "float" if operands[0].dtype == torch.float32 else "double",
        group_nodes and indexed and count >= 1024,
        operands[0].device,
        tuple(result_ids[id(value)] for value in initialize),
        batch_paths,
        indexed,
        0
        if pair_index is None
        else (1 if pair_index.ndim == 1 else pair_index.shape[0]),
        input_order,
    )
    # Inductor can overwrite a temporary index without changing its version.
    # Share the permutation across phases of this call only.
    orders = {
        owner: torch.argsort(source if owner == 0 else target, stable=True)
        for owner in {
            owner
            for phase in phases
            for owner, _ in (
                phase[2] if isinstance(phase[2], tuple) else ((phase[2], 1),)
            )
        }
        if owner >= 0 and not input_order
    }
    pointers = [value.data_ptr() for value in (*operands, *results)]
    if pair_index is not None:
        pointers.append(pair_index.data_ptr())
    # A longer tile amortizes the shared-weight reduction on dense graphs.
    row_size = ROW_SIZE
    if (
        indexed
        and count >= 65536
        and pair_index is None
        and shared is None
        and operands[0].dtype == torch.float32
        and all(values[1].size(0) == 1 for _, values, _, _ in calls)
    ):
        row_size = 32 if count >= 64 * operands[0].size(0) else 16
    threads = 0
    if (
        indexed
        and count >= 8192
        and phases
        and not torch.are_deterministic_algorithms_enabled()
    ):
        threads = tuned_threads(
            phases, operands, results, source, target, orders, pair_index, row_size
        )
    launch_phases(
        phases,
        pointers,
        source,
        target,
        orders,
        count,
        row_size,
        operands[0].device,
        threads,
    )


@lru_cache(maxsize=256)
def thread_options(phases):
    key = tuple((KERNEL_DIGESTS[k], default) for k, _, _, default in phases)
    choices = tuple(
        size
        for size in (64, 128, 256)
        if any(default != size for _, _, _, default in phases)
        and all(k.active_blocks(size, 0) for k, _, _, _ in phases)
    )
    return key, (0, *choices)


def tuned_threads(phases, operands, results, source, target, orders, pairs, rows):
    """Compare the complete contraction on private buffers, never a live accumulation."""
    if sum(t.nbytes for t in results) > 32 << 20:
        return 0
    kernels_key, options = thread_options(phases)
    device = source.device
    count = source.numel()
    key = (
        source_key(__file__),
        kernels_key,
        rows,
        (count - 1).bit_length(),
        tuple((len(t) - 1).bit_length() for t in results),
    )
    scratch = []

    def run(threads):
        if not scratch:
            scratch.extend(torch.empty_like(t) for t in results)
        for output in scratch:
            output.zero_()
        pointers = [t.data_ptr() for t in (*operands, *scratch)]
        if pairs is not None:
            pointers.append(pairs.data_ptr())
        launch_phases(
            phases, pointers, source, target, orders, count, rows, device, threads
        )

    try:
        return select_schedule(
            key,
            device,
            options,
            run,
            lambda: [t.clone() for t in scratch],
            matches=outputs_match,
        )
    except torch.OutOfMemoryError:
        return 0


def launch_phases(
    phases, pointers, source, target, orders, count, row_size, device, override
):
    indexed = source is not None
    launches = []
    for kernel, width, owner, default in phases:
        threads = override or default
        if isinstance(owner, tuple):
            arguments = [
                *pointers,
                source.data_ptr() if indexed else 0,
                target.data_ptr() if indexed else 0,
                orders[0].data_ptr() if 0 in orders else 0,
                orders[1].data_ptr() if 1 in orders else 0,
                count,
                ROW_SIZE,
            ]
            warps = threads // 32
            edge_blocks = (count + warps - 1) // warps
            node_blocks = (count + ROW_SIZE * warps - 1) // (ROW_SIZE * warps)
            blocks = sum(
                (node_blocks if index >= 0 else edge_blocks) * channels
                for index, channels in owner
            )
            widths = {channels for _, channels in owner}
            columns = widths.pop() if len(widths) == 1 else 1
            launches.append((kernel, arguments, blocks // columns, columns, threads, 0))
            continue
        rows = row_size if owner >= 0 else 1
        tasks = (count + rows - 1) // rows
        arguments = [
            *pointers,
            source.data_ptr() if indexed else 0,
            target.data_ptr() if indexed else 0,
            orders[owner].data_ptr() if owner in orders else 0,
            count,
            tasks,
            rows,
        ]
        launches.append(
            (
                kernel,
                arguments,
                (tasks + threads // 32 - 1) // (threads // 32),
                (width + 31) // 32,
                threads,
                0,
            )
        )
    runtime().launch(launches, torch.cuda.current_stream(device).cuda_stream)


def contract(
    metadata,
    program,
    source,
    target,
    operands,
    results,
    batch_paths=False,
    pair_index=None,
    projection_workspace_bytes=None,
    *,
    initialize=False,
):
    """Contract without saving edge messages or full projected edge weights."""
    if initialize:
        count = operands[0].shape[0] if source is None else source.numel()
        if not count or not parse_metadata(metadata)[0]:
            for result in results:
                result.zero_()
            return
    device, dtype = operands[0].device, operands[0].dtype
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("The O3 CUDA convolution requires float32 or float64.")
    if any(value.device != device or value.dtype != dtype for value in operands):
        raise ValueError("Convolution operands must share a device and dtype.")
    if (source is None) != (target is None):
        raise ValueError("Both graph indices must be supplied or omitted.")
    if source is not None:
        if source.dtype != torch.int64 or target.dtype != torch.int64:
            raise TypeError("Edge indices must have dtype int64.")
        if source.device != device or target.device != device:
            raise ValueError("Edge indices and features must be on the same device.")
    required = {
        mapping[i]
        for mapping, _, pairs in program
        for output, _ in pairs
        for i in range(len(mapping))
        if i != output
    }
    contiguous = {}
    prepared = []
    for i, value in enumerate(operands):
        if i in required and not value.is_contiguous():
            if id(value) not in contiguous:
                contiguous[id(value)] = value.contiguous()
            value = contiguous[id(value)]
        prepared.append(value)
    operands = tuple(prepared)
    if source is not None:
        source, target = source.contiguous(), target.contiguous()
    calls = [
        (
            tuple(role for role, _ in pairs),
            tuple(operands[i] for i in mapping),
            tuple(results[slot] for _, slot in pairs),
            weighted,
        )
        for mapping, weighted, pairs in program
    ]
    paths, weight_numel, *_ = parse_metadata(metadata)
    projected = [call for call in calls if call[1][2].numel()]
    direct = [call for call in calls if not call[1][2].numel()]
    if pair_index is not None:
        if (
            projected
            or pair_index.dtype != torch.long
            or pair_index.device != device
            or pair_index.ndim not in (1, 2)
            or pair_index.shape[-1] != source.numel()
            or (pair_index.ndim == 2 and pair_index.shape[0] < 1)
        ):
            raise ValueError(
                "Compact weights require int64 row indices of shape (edges,) or (terms, edges)."
            )
        pair_index = pair_index.contiguous()
    with torch.cuda.device(device):
        # Only the complete receiver-owned plan assigns all output columns.
        if (
            len(calls) == 1
            and direct
            and try_segmented(metadata, source, target, direct[0], pair_index)
        ):
            return
        if initialize:
            for result in results:
                result.zero_()
        if direct:
            # A zero-sized projection has an identically zero derivative.
            direct = [
                (
                    tuple(role for role in outputs if role != 2),
                    values,
                    tuple(
                        value for role, value in zip(outputs, destinations) if role != 2
                    ),
                    weighted,
                )
                for outputs, values, destinations, weighted in direct
                if any(role != 2 for role in outputs)
            ]
            if direct:
                contract_direct(
                    metadata,
                    source,
                    target,
                    direct,
                    batch_paths=batch_paths,
                    pair_index=pair_index,
                )
        if projected:
            if (
                projection_workspace_bytes is None
                and len(calls) == 1
                and try_projection(metadata, source, target, projected[0])
            ):
                return
            if source is None:
                source = target = torch.arange(operands[0].shape[0], device=device)
            # Trace branches and angular tiles can share one radial column.
            columns = [p[8] for p in paths if p[8] >= 0]
            project(
                weight_numel,
                source,
                target,
                projected,
                partial(contract_direct, metadata, batch_paths=batch_paths),
                complete=len(set(columns)) == len(columns)
                and sum(p[3] * p[4] for p in paths if p[8] >= 0) == weight_numel,
                output_role=4,
                chunk_size=CHUNK_SIZE,
                workspace_bytes=min(
                    WORKSPACE_BYTES
                    if projection_workspace_bytes is None
                    else min(projection_workspace_bytes, WORKSPACE_BYTES),
                    torch.cuda.get_device_properties(device).total_memory // 16,
                ),
            )


def contraction(
    metadata: str,
    program: str,
    source: torch.Tensor | None,
    target: torch.Tensor | None,
    operands: list[torch.Tensor],
    *,
    batch_paths: bool = False,
    projection_workspace_bytes=None,
) -> list[torch.Tensor]:
    """Run sparse contractions outside the tensor tracing boundary."""
    from ..graph import convolution

    results = o3_outputs(metadata, program, source, target, operands)
    terms = parse_metadata(program)

    def run(inputs, outputs):
        source, target, *values = inputs
        contract(
            metadata,
            terms,
            source,
            target,
            values,
            outputs,
            batch_paths,
            projection_workspace_bytes=projection_workspace_bytes,
            initialize=True,
        )

    if source is None:
        run((source, target, *operands), results)
    else:
        convolution(
            "o3",
            (metadata, program, batch_paths, projection_workspace_bytes),
            run,
            source,
            target,
            operands,
            results,
            terms,
            4,
        )
    return results
