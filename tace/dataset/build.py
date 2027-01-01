################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import multiprocessing
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import ExitStack, closing
from itertools import batched

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from tqdm import tqdm

from .graph import batch_geometry, from_records, record_geometry
from .io.cache import (
    read_cache_metadata,
)
from .io.read import SourceBatches
from .io.records import record_from_atoms
from .io.store import (
    DEFAULT_MAX_BUFFER_BYTES,
    DEFAULT_MAX_OPEN_SHARDS,
    DEFAULT_SHARD_BYTES,
    DEFAULT_SHARD_SIZE,
    DEFAULT_TRANSACTION_BYTES,
    GraphDatasetLMDB,
    build_graph_store,
    write_graphs,
)
from .neighbors import DEFAULT_NL_BACKEND, get_neighborhood_batch


class GraphProgress:
    """Track a split by graph count or compressed input bytes on rank zero."""

    def __init__(self, total, stage):
        self.stage = stage
        self.count = 0
        self.bar = None
        self.disabled = (
            dist.is_available() and dist.is_initialized() and dist.get_rank() != 0
        )
        self.total = total.limit if isinstance(total, SourceBatches) else total
        self.started = time.monotonic()
        self.members = deque()
        self.start = (0, 0)
        if not self.disabled and isinstance(total, SourceBatches) and not self.total:
            self.bar = tqdm(
                total=total.input_bytes,
                desc=f"{stage} graphs",
                bar_format="{l_bar}{bar}| {postfix[0]:,}  {postfix[1]:,.0f} graph/s  [{elapsed}<{remaining}]",
                postfix=(0, 0),
                dynamic_ncols=True,
            )

    def member(self, size, end):
        """Interpolate archive progress only within the indexed member."""
        if self.total is None and not self.disabled:
            n, offset = self.members[-1] if self.members else self.start
            self.members.append((n + size, max(offset, end)))

    def update(self, count, *, finished=False):
        self.count += count
        if not self.disabled and self.total is None and self.bar is not None:
            bar = self.bar
            while self.members and self.count >= self.members[0][0]:
                self.start = self.members.popleft()
            n, position = self.start
            if self.members:
                stop, end = self.members[0]
                position += (end - position) * (self.count - n) // (stop - n)
            if count or finished:
                elapsed = max(time.monotonic() - self.started, 1e-6)
                bar.postfix = (self.count, self.count / elapsed)
                bar.update(
                    (bar.total if finished else min(position, bar.total - 1)) - bar.n
                )
        elif count and not self.disabled:
            if self.bar is None:
                self.bar = tqdm(
                    total=self.total,
                    desc=f"{self.stage} graphs",
                    unit="graph",
                    dynamic_ncols=True,
                )
            self.bar.update(count)
        if finished:
            self.close()

    def track(self, graphs, batch_size):
        """Count assembled graphs independently of LMDB transaction boundaries."""
        count = 0
        try:
            for graph in graphs:
                yield graph
                count += 1
                if count == batch_size:
                    self.update(count)
                    count = 0
        finally:
            self.update(count)

    def close(self):
        """Close without advancing the count, including after failed builds."""
        if self.bar is not None:
            self.bar.close()


def read_records(source, indices):
    """Read a batch without constructing ASE calculators."""
    if hasattr(source, "get_records"):
        return source.get_records(indices)
    return [record_from_atoms(source[index]) for index in indices]


def graph_devices(device, backend, *, single_device=False):
    """Resolve graph devices using CUDA's visible, process-local indices.

    Offline auto selection uses every visible GPU. Online auto selection keeps
    ``cuda`` unindexed so it follows the current device of the training rank.
    """
    multiple = isinstance(device, Sequence) and not isinstance(device, (str, bytes))
    if single_device and (multiple or device == "all"):
        raise ValueError(
            "on_the_fly graph construction requires one explicit device; "
            "use storage_mode='lmdb' or 'memory' "
            "for multi-GPU preprocessing."
        )
    if device is None and backend == "alchemiops":
        # Match explicit-list discovery. is_available() can use a stale CUDA
        # runtime probe while device_count() discovers GPUs through NVML; it
        # must not gate discovery or silently divert a GPU build to CPU.
        count = torch.cuda.device_count()
        if not count:
            return ["cpu"]
        return ["cuda"] if single_device else [f"cuda:{i}" for i in range(count)]
    if isinstance(device, int) and not isinstance(device, bool):
        device = str(torch.device("cuda", device))
    if not multiple and device != "all":
        return [device]
    if backend != "alchemiops":
        raise ValueError(
            "Multiple graph devices require neighborlist_backend='alchemiops'."
        )
    count = torch.cuda.device_count()
    devices = list(device) if multiple else [f"cuda:{index}" for index in range(count)]
    if not devices:
        raise ValueError(
            "Multi-GPU graph construction requires at least one CUDA device."
        )
    resolved = []
    for value in devices:
        item = (
            torch.device("cuda", value)
            if isinstance(value, int) and not isinstance(value, bool)
            else torch.device(value)
        )
        index = (
            torch.cuda.current_device()
            if item.type == "cuda" and item.index is None and count
            else item.index
        )
        if item.type != "cuda" or index is None or not 0 <= index < count:
            raise ValueError(f"Graph device {value!r} is not a visible CUDA device.")
        name = f"cuda:{index}"
        if name in resolved:
            raise ValueError(f"Duplicate graph device: {name}")
        resolved.append(name)
    return resolved


def initialize_graph_writer(devices, completed):
    """Assign each spawned writer a fixed CUDA device and a shared batch counter."""
    global _WRITTEN_GRAPHS
    _WRITTEN_GRAPHS = completed
    torch.cuda.set_device(devices.get())


def write_gpu_graphs(
    source,
    element,
    options,
    start,
    stop,
    directories,
    stage,
    batch_size,
    writer_options,
):
    """Build an ordered partition without transferring records or graphs over IPC."""

    def chunks():
        if stop is None:
            yield from batched(source.iter_records(), batch_size)
        else:
            for first in range(start, stop, batch_size):
                yield read_records(source, range(first, min(first + batch_size, stop)))

    def graphs():
        for records in chunks():
            yield from from_records(element, records, **options, device="cuda")
            if stop is not None:
                with _WRITTEN_GRAPHS.get_lock():
                    _WRITTEN_GRAPHS.value += len(records)

    try:
        dataset = write_graphs(graphs(), directories, stage, **writer_options)
        dataset.close()
        return len(dataset)
    finally:
        if hasattr(source, "close"):
            source.close()


def graph_inputs(source):
    """Stage at most one input ahead of the active graph workers."""
    if not isinstance(source, SourceBatches):
        yield source, len(source), None, None
        return
    with (
        closing(source.members()) as members,
        ThreadPoolExecutor(max_workers=1) as reader,
    ):
        pending = reader.submit(next, members, None)
        try:
            while True:
                member = pending.result()
                pending = None
                if member is None:
                    return
                data, size, end, cleanup = member
                with cleanup:
                    pending = reader.submit(next, members, None)
                    yield data, size, end, cleanup
        finally:
            if pending is not None and not pending.cancel():
                member = pending.result()
                if member is not None:
                    member[-1].close()


def write_multi_gpu_graphs(
    source,
    element,
    options,
    devices,
    shard_dirs,
    stage,
    batch_size,
    progress,
    **writer_options,
):
    """Build independent LMDB partitions and publish their ordered index."""
    if batch_size < 1:
        raise ValueError("Graph batch_size must be positive.")
    if writer_options["shard_size"] < 1:
        raise ValueError("Graph shard_size must be positive.")

    def build(directories, build_stage, writer_options):
        context = multiprocessing.get_context("spawn")
        completed = context.Value("q", 0)
        width = len(devices)
        trajectories = deque()

        def finish_trajectory():
            future, end, cleanup = trajectories.popleft()
            with cleanup:
                n = future.result()
            progress.member(n, end)
            completed.value += n
            progress.update(n)

        def release_trajectories():
            while trajectories:
                trajectories.popleft()[-1].close()

        with (
            closing(context.SimpleQueue()) as slots,
            closing(graph_inputs(source)) as inputs,
            ExitStack() as lifetime,
        ):
            # On failure, release staged files only after the pool has stopped.
            lifetime.callback(release_trajectories)
            for device in devices:
                slots.put(device)
            with ProcessPoolExecutor(
                max_workers=width,
                mp_context=context,
                initializer=initialize_graph_writer,
                initargs=(slots, completed),
            ) as executor:
                if isinstance(source, SourceBatches):
                    # Start CUDA contexts alongside the first extraction.
                    for _ in devices:
                        executor.submit(torch.cuda.current_device)

                def submit(data, start, stop, index):
                    offset = index % len(directories)
                    return executor.submit(
                        write_gpu_graphs,
                        data,
                        element,
                        options,
                        start,
                        stop,
                        directories[offset:] + directories[:offset],
                        f"{build_stage}_shard{index:06d}_part",
                        batch_size,
                        writer_options,
                    )

                index = 0
                for data, size, end, cleanup in inputs:
                    if size is None:
                        future = submit(data, 0, None, index)
                        trajectories.append((future, end, cleanup.pop_all()))
                        index += 1
                        if len(trajectories) >= 2 * width:
                            finish_trajectory()
                        continue
                    while trajectories:
                        finish_trajectory()
                    if end is not None:
                        progress.member(size, end)
                    batches = (size + batch_size - 1) // batch_size
                    waves = min(4, (batches + 32 * width - 1) // (32 * width))
                    per_part = (batches + waves * width - 1) // (waves * width)
                    step = min(per_part * batch_size, writer_options["shard_size"])
                    pending = set()
                    start = 0
                    while start < size or pending:
                        while start < size and len(pending) < 2 * width:
                            stop = min(start + step, size)
                            pending.add(submit(data, start, stop, index))
                            index += 1
                            start = stop
                        done, pending = wait(
                            pending, timeout=0.25, return_when=FIRST_COMPLETED
                        )
                        progress.update(completed.value - progress.count)
                        for future in done:
                            future.result()
                while trajectories:
                    finish_trajectory()

    return build_graph_store(build, shard_dirs, stage, **writer_options)


def iter_gpu_graphs(element, options, chunks, devices):
    """Build independent CUDA batches with bounded, ordered results.

    Only packed geometry and NumPy neighbor arrays cross process boundaries.
    Source reads, labels, graph assembly, and cache writes stay in the parent.
    """
    with ExitStack() as stack:
        executors = [
            stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=torch.cuda.set_device,
                    initargs=(device,),
                )
            )
            for device in devices
        ]
        pending = deque()
        try:
            for batch, records in enumerate(chunks):
                slot = batch % len(devices)
                future = executors[slot].submit(
                    get_neighborhood_batch,
                    **batch_geometry([record_geometry(r) for r in records]),
                    cutoff=options["cutoff"],
                    backend="alchemiops",
                    device=devices[slot],
                )
                pending.append((records, future))
                if len(pending) >= 2 * len(devices):
                    records, future = pending.popleft()
                    yield from from_records(
                        element, records, neighborhood=future.result(), **options
                    )
            while pending:
                records, future = pending.popleft()
                yield from from_records(
                    element, records, neighborhood=future.result(), **options
                )
        finally:
            for _, future in pending:
                future.cancel()


def iter_graphs(
    source, element, options, batch_size=256, workers=0, device=None, *, progress=None
):
    """Build bounded batches; source database access stays in the calling thread."""
    if batch_size < 1 or workers < 0:
        raise ValueError("Graph batch_size must be positive and workers non-negative.")
    chunks = (
        source.batches(batch_size, progress)
        if isinstance(source, SourceBatches)
        else (
            read_records(source, range(start, min(start + batch_size, len(source))))
            for start in range(0, len(source), batch_size)
        )
    )
    devices = graph_devices(
        device, options.get("neighborlist_backend", DEFAULT_NL_BACKEND)
    )
    if len(devices) > 1:
        yield from iter_gpu_graphs(element, options, chunks, devices)
        return
    device = devices[0]
    if not workers or (device is not None and torch.device(device).type != "cpu"):
        for records in chunks:
            yield from from_records(element, records, **options, device=device)
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = []
        for records in chunks:
            pending.append(
                executor.submit(
                    from_records, element, records, **options, device=device
                )
            )
            if len(pending) >= 2 * workers:
                yield from pending.pop(0).result()
        for future in pending:
            yield from future.result()


class OnTheFlyGraphDataset(Dataset):
    """Construct graph batches from an indexed structure source.

    Parameters
    ----------
    source : Sequence
        Structures or an indexed record source.
    options : dict
        Arguments forwarded to graph construction.
    device : str, optional
        Neighbor-search device. CUDA requires a loader without worker processes.
    """

    def __init__(self, source, options, device=None, fields=None):
        self.source = source
        self.options = options
        self.device = graph_devices(
            device,
            options.get("neighborlist_backend", DEFAULT_NL_BACKEND),
            single_device=True,
        )[0]
        self.fields = None if fields is None else frozenset(fields)

    def __len__(self):
        return len(self.source)

    def __getitems__(self, indices):
        graphs = from_records(
            None, read_records(self.source, indices), **self.options, device=self.device
        )
        if self.fields is not None:
            for graph in graphs:
                for key in set(graph.keys()) - self.fields - {"num_nodes"}:
                    del graph[key]
        return graphs

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def close(self):
        close = getattr(self.source, "close", None)
        if close is not None:
            close()

    def project(self, fields):
        if self.fields is not None:
            fields = set(fields).intersection(self.fields)
        return type(self)(self.source, self.options, self.device, fields)


def create_graphs(
    atoms_list,
    element,
    for_dataset,
    stage,
    shard_dirs,
    storage_mode="lmdb",
    shard_size=DEFAULT_SHARD_SIZE,
    cache_size=0,
    existing_dataset=None,
    batch_size=256,
    workers=0,
    device=None,
    transaction_bytes=DEFAULT_TRANSACTION_BYTES,
    shard_bytes=DEFAULT_SHARD_BYTES,
    max_buffer_bytes=DEFAULT_MAX_BUFFER_BYTES,
    max_open_shards=DEFAULT_MAX_OPEN_SHARDS,
    graph_config=None,
    source_name=None,
):
    """Load complete graph shards or build them with bounded memory."""
    if existing_dataset is not None:
        return existing_dataset
    if storage_mode not in ("lmdb", "memory", "on_the_fly"):
        raise ValueError(f"Unknown storage_mode: {storage_mode!r}")
    if storage_mode == "on_the_fly":
        if atoms_list is None:
            raise ValueError(
                f"No source or complete graph cache available for {stage}."
            )
        return OnTheFlyGraphDataset(atoms_list, for_dataset, device)
    # Offline datasets own complete graph records after construction. Keeping
    # their raw readers open would pin SQLite/trajectory files on Windows and
    # retain mappings for training that only reads the finished graph store.
    with ExitStack() as cleanup:
        close = getattr(atoms_list, "close", None)
        if close is not None:
            cleanup.callback(close)
        if (
            storage_mode == "lmdb"
            and (metadata := read_cache_metadata(shard_dirs, stage)) is not None
        ):
            return GraphDatasetLMDB.from_metadata(
                metadata,
                cache_size=cache_size,
                max_open_shards=max_open_shards,
            )
        if atoms_list is None:
            raise ValueError(
                f"No source or complete graph cache available for {stage}."
            )
        distributed_memory = (
            storage_mode == "memory"
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )
        backend = for_dataset.get("neighborlist_backend", DEFAULT_NL_BACKEND)
        if distributed_memory and device is None:
            device = graph_devices(None, backend, single_device=True)[0]
        devices = graph_devices(device, backend)
        if distributed_memory and len(devices) > 1:
            raise ValueError(
                "DDP memory-mode preprocessing cannot use multiple graph GPUs: "
                "every rank would build the full dataset on all selected devices. "
                "Use storage_mode='lmdb' for rank-zero "
                "multi-GPU preprocessing, "
                "or select one rank-local graph_device."
            )
        writer_options = dict(
            shard_size=shard_size,
            transaction_bytes=transaction_bytes,
            shard_bytes=shard_bytes,
            cache_size=cache_size,
            max_buffer_bytes=max_buffer_bytes,
            max_open_shards=max_open_shards,
            graph_config=graph_config,
        )
        if workers < 0:
            raise ValueError("Graph workers must be non-negative.")
        streaming = isinstance(atoms_list, SourceBatches)
        label = f"{stage}/{source_name}" if source_name else stage
        progress = GraphProgress(atoms_list if streaming else len(atoms_list), label)
        cleanup.callback(progress.close)
        if storage_mode == "lmdb" and len(devices) > 1:
            dataset = write_multi_gpu_graphs(
                atoms_list,
                element,
                for_dataset,
                devices,
                shard_dirs,
                stage,
                batch_size,
                progress,
                **writer_options,
            )
        else:
            graphs = iter_graphs(
                atoms_list,
                element,
                for_dataset,
                batch_size,
                workers,
                device,
                **({"progress": progress} if streaming else {}),
            )
            if storage_mode == "memory":
                dataset = GraphDatasetLMDB([], in_memory=True)
                dataset.data_list = list(progress.track(graphs, batch_size))
                dataset.length = len(dataset.data_list)
            else:
                dataset = write_graphs(
                    progress.track(graphs, batch_size),
                    shard_dirs,
                    stage,
                    **writer_options,
                )
        progress.update(0, finished=True)
        return dataset
