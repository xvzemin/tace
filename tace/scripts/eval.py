################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from glob import glob
from pathlib import Path

import ase.io
import torch
from tqdm import tqdm

from tace import load_tace
from tace.dataset.build import OnTheFlyGraphDataset
from tace.dataset.dataloader import GraphDataLoader
from tace.dataset.io.read import HOW_TO_READ, file_reader
from tace.dataset.io.store import GraphDatasetLMDB
from tace.dataset.neighbors import DEFAULT_NL_BACKEND, NL_BACKEND
from tace.dataset.quantity import PROPERTIES, KeySpecification
from tace.dataset.sampler import device_batches
from tace.training.metrics import SourceMetrics
from tace.utils.env import resolve_device
from tace.utils.logger import num_params


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict properties using a trained model. "
        "You could also print test metrics."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="ASE input or TACE graph LMDB shard, directory, or shard glob",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="predict.xyz",
        help="Path to ASE-writeable output file",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        required=True,
        help="Model file or registered foundation model name",
    )
    parser.add_argument(
        "-t", "--test", type=int, default=0, help="print test set metric"
    )
    parser.add_argument(
        "-e", "--ema", type=int, default=1, help="Use EMA parameters during evaluation"
    )
    parser.add_argument(
        "-b",
        "--global_batch",
        type=int,
        default=16,
        help="Structures per batch across all devices",
    )
    parser.add_argument(
        "-sd",
        "--scalar_descriptor",
        type=int,
        default=0,
        help="if a scalar descriptor exists, output to xyz",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float64"],
        help="Tensor precision",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Auto uses all visible GPUs or CPU. Use cpu, cuda or cuda:N for one device.",
    )
    parser.add_argument(
        "--nl_backend",
        type=str,
        default=DEFAULT_NL_BACKEND,
        choices=NL_BACKEND,
        help="nl_backend",
    )

    parser.add_argument(
        "--keys",
        type=KeySpecification.from_yaml,
        default=KeySpecification(),
        help="YAML mapping from properties to input fields",
    )
    return parser.parse_args()


def iter_input_paths(path: Path):
    if path.is_dir() and path.suffix != ".lmdb":
        for child in sorted(path.iterdir()):
            yield from iter_input_paths(child)
    else:
        yield path


def read_inputs(args):
    """Read structures once or open graph shards for indexed access."""
    paths = sorted(
        {
            path.resolve()
            for match in glob(str(Path(args.input).expanduser()), recursive=True)
            for path in iter_input_paths(Path(match))
        }
    )
    if not paths:
        raise FileNotFoundError(f"No input files found: {args.input}")
    from ase.io.formats import UnknownFileTypeError, filetype, ioformats

    shards = [path for path in paths if path.is_dir() and path.suffix == ".lmdb"]
    frames = []
    for path in paths:
        # ASE recognises JSON as a database, including cache metadata.
        if path.is_dir() or (shards and path.name == "metadata.json"):
            continue
        backend = file_reader(path, "auto")
        if backend == "ase":
            try:
                fmt = ioformats.get(filetype(str(path)))
            except UnknownFileTypeError:
                continue
            if fmt is None or not fmt.can_read:
                continue
        frames.extend(HOW_TO_READ[backend](str(path)))
    if frames:
        return frames, False
    if not shards:
        raise ValueError(f"No readable structures found: {args.input}")
    print(
        f"Reading {len(shards)} graph shards directly. Cached neighbors must "
        "match the model cutoff."
    )
    return GraphDatasetLMDB(shards), True


def attach_predictions(frames, batch, outputs, target_property, scalar_descriptor):
    """Store predictions on the corresponding ASE frames in this batch."""
    ptr = batch.ptr.tolist()
    for p in target_property:
        scope = PROPERTIES[p]["scope"]
        rank = PROPERTIES[p]["rank"]
        values = outputs[p].detach().cpu()
        key = f"TACE_{p}"
        if scope == "per-edge":
            edge_batch = batch.batch[batch.edge_index[0]].cpu()
        pair_start = 0
        for i, atoms in enumerate(frames):
            start, end = ptr[i : i + 2]
            if scope == "per-atom":
                atoms.arrays[key] = values[start:end].numpy().reshape(-1, 3**rank)
            elif scope == "per-edge":
                atoms.info[key] = values[edge_batch == i].numpy().reshape(-1)
            elif scope == "per-pair":
                pair_end = pair_start + (end - start) ** 2
                atoms.info[key] = values[pair_start:pair_end].numpy()
                pair_start = pair_end
            elif scope == "per-system" and rank == 0:
                atoms.info[key] = values[i].item()
            else:
                atoms.info[key] = values[i].numpy().reshape(-1)
    if scalar_descriptor and outputs.get("scalar_descriptor") is not None:
        descriptors = outputs["scalar_descriptor"].detach().cpu().numpy()
        for i, atoms in enumerate(frames):
            atoms.arrays["TACE_scalar_descriptor"] = descriptors[ptr[i] : ptr[i + 1]]


def ordered_batches(loader, primary):
    """Map size-grouped Hessian batches back to their input frames."""
    offset = 0
    for step in tqdm(loader, disable=not primary):
        if isinstance(step, list):
            for batch in step:
                yield batch, [offset + i for i in batch._input_order]
            offset += sum(b.num_graphs for b in step)
        else:
            yield step, range(offset, offset + step.num_graphs)
            offset += step.num_graphs


def evaluate(args, device, dataset, graph_input, batch_size):
    """Evaluate independent structures on one device in input order."""
    if device.type == "cuda":
        torch.cuda.set_device(device)
    frames = [None] * len(dataset) if graph_input else dataset
    model = load_tace(
        args.model,
        device,
        strict=True,
        use_ema=args.ema,
        dtype=args.dtype,
        execution="eager",
    )
    primary = device.index in (None, 0) or args.device != "auto"
    if primary:
        print(f"Number of parameters: {num_params(model)}")
    cutoff = model.get_cutoff()
    element = model.get_torch_element()
    # Metrics merge by row. Model property sets can iterate in different
    # orders in independently spawned Python interpreters.
    target_property = sorted(model.get_target_property())
    embedding_property = model.get_embedding_property()
    from tace.execution.inference import prepare_inference

    model.eval()
    model.requires_grad_(False)
    model = prepare_inference(model)

    metrics = (
        SourceMetrics("test", [], target_property).to(device) if args.test else None
    )
    if not graph_input:
        dataset = OnTheFlyGraphDataset(
            frames,
            dict(
                cutoff=cutoff,
                keyspec=args.keys,
                target_property=target_property,
                embedding_property=embedding_property,
                neighborlist_backend=args.nl_backend,
                training=bool(args.test),
            ),
            device=device,
        )
    dataloader = GraphDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        hvp_num_vectors=0 if args.test and "hessian" in target_property else None,
    )
    for batch, indices in ordered_batches(dataloader, primary):
        if graph_input:
            for i, graph in zip(indices, batch.to_graphs(), strict=True):
                frames[i] = ase.Atoms(
                    numbers=graph.atomic_numbers.cpu().numpy(),
                    positions=graph.positions.cpu().numpy(),
                    cell=graph.lattice.reshape(3, 3).cpu().numpy(),
                    pbc=graph.pbc.reshape(3).cpu().numpy(),
                )
            batch.apply(lambda x: x.double() if x.is_floating_point() else x)
        batch.to(device)
        if graph_input:
            batch.node_type = element.z2idx(batch.atomic_numbers)
        for p in target_property:
            for requires_grad_p in PROPERTIES[p]["requires_grad_with"]:
                if requires_grad_p in batch:
                    batch[requires_grad_p].requires_grad_(True)

        with torch.enable_grad():
            outputs = model(batch)
            if metrics is not None:
                with torch.no_grad():
                    metrics.update(outputs, batch)

        attach_predictions(
            [frames[i] for i in indices],
            batch,
            outputs,
            [
                p
                for p in target_property
                if p != "hessian" or "hessian_graphs" not in batch
            ],
            args.scalar_descriptor,
        )
        del outputs

    return frames, metrics.cpu() if metrics is not None else None


def evaluation_devices(device, count):
    """Use at most one GPU per independent structure."""
    selected = resolve_device(device)
    if selected.type != "cuda":
        return [selected]
    if device == "auto":
        return [
            torch.device("cuda", i)
            for i in range(min(count, torch.cuda.device_count()))
        ]
    if selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
    return [selected]


def evaluation_indices(count, global_batch, rank, world_size):
    """Restart round-robin assignment at each global batch, including the tail."""
    if global_batch % world_size == 0:
        return range(rank, count, world_size)
    return [
        i
        for start in range(0, count, global_batch)
        for i in range(start + rank, min(start + global_batch, count), world_size)
    ]


def main():
    args = parse_args()
    dataset, graph_input = read_inputs(args)
    count = len(dataset)
    if not count:
        raise ValueError(f"No structures found: {args.input}")
    devices = evaluation_devices(args.device, count)
    start_time = time.perf_counter()
    try:
        batches = device_batches(args.global_batch, len(devices))
        devices = devices[: len(batches)]
        print(f"Inference devices: {', '.join(map(str, devices))}")
        if len(devices) == 1:
            predictions, metrics = evaluate(
                args, devices[0], dataset, graph_input, batches[0]
            )
        else:
            predictions, metrics = [None] * count, None
            with ProcessPoolExecutor(
                len(devices), mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                jobs = []
                for i, device in enumerate(devices):
                    indices = evaluation_indices(
                        count, args.global_batch, i, len(devices)
                    )
                    shard = (
                        torch.utils.data.Subset(dataset, indices)
                        if graph_input
                        else [dataset[j] for j in indices]
                    )
                    job = pool.submit(
                        evaluate, args, device, shard, graph_input, batches[i]
                    )
                    jobs.append((indices, job))
                for indices, job in jobs:
                    rows, partial = job.result()
                    for index, row in zip(indices, rows, strict=True):
                        predictions[index] = row
                    if metrics is None:
                        metrics = partial
                    else:
                        metrics.merge_state(partial)
    finally:
        if graph_input:
            dataset.close()
    print(
        f"Inference finished in {time.perf_counter() - start_time:.2f} s "
        f"(global_batch={args.global_batch})"
    )
    if metrics is not None:
        print("\n====== Evaluation Metrics ======")
        print(metrics.format_table(metrics.compute()))
    ase.io.write(args.output, predictions, format="extxyz")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
