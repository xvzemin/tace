################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
import copy
import time
from glob import glob
from pathlib import Path
from typing import Dict

import ase.io
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from tace.dataset.datamodule import GraphDatasetLMDB
from tace.dataset.graph import from_atoms
from tace.dataset.neighbour_list import DEFAULT_NL_BACKEND, NL_BACKEND
from tace.dataset.quantity import (
    PROPERTIES,
    KeySpecification,
    update_keyspec_from_kwargs,
)
from tace.dataset.read import HOW_TO_READ, check_keys
from tace.foundations.u_shift import shift_energy_labels
from tace.lightning import load_tace
from tace.utils.env import resolve_device
from tace.utils.logger import num_params
from tace.utils.metrics import build_metrics, update_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict properties using a trained model. "
        "You could also print test metrics."
    )
    parser.add_argument(
        "--conv-weights", help="Frozen radial weights: spline, sample, or a YAML file"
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
        "-b", "--batch_size", type=int, default=16, help="Batch size for inference"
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
        default=resolve_device().type,
        choices=["cpu", "cuda"],
        help="Device for inference",
    )
    parser.add_argument(
        "--nl_backend",
        type=str,
        default=DEFAULT_NL_BACKEND,
        choices=NL_BACKEND,
        help="nl_backend",
    )

    # Keys for properties, if need print test metrics
    for k, v in PROPERTIES.items():
        if v["enable_prediction"] or v["enable_embedding"]:
            parser.add_argument(f"--{k}_key", type=str, default=f"{k}")
    return parser.parse_args()


def iter_input_paths(path: Path):
    if path.is_dir() and path.suffix not in {
        ".lmdb",
    }:
        for child in sorted(path.iterdir()):
            yield from iter_input_paths(child)
    else:
        yield path


def main():
    args = parse_args()
    paths = sorted(
        {
            path.resolve()
            for match in glob(str(Path(args.input).expanduser()), recursive=True)
            for path in iter_input_paths(Path(match))
        }
    )
    if not paths:
        raise FileNotFoundError(f"No input files found: {args.input}")
    graph_input = all(path.is_dir() and path.suffix == ".lmdb" for path in paths)
    if graph_input:
        dataset = GraphDatasetLMDB(paths, cache_size=0)
        atoms_list_copy = []
        print(
            f"Reading {len(paths)} graph shards directly. Cached neighbors must "
            "match the model cutoff and max_neighbors."
        )
    else:
        atomsList = []
        for path in paths:
            if path.is_dir() and path.suffix == ".lmdb":
                continue
            backend = {".db": "ase_db", ".aselmdb": "fair_aselmdb"}.get(
                path.suffix, "ase"
            )
            if backend == "ase":
                from ase.io.formats import UnknownFileTypeError, filetype, ioformats

                try:
                    detected = filetype(str(path))
                except UnknownFileTypeError:
                    continue
                if detected not in ioformats:
                    continue
            atomsList.extend(HOW_TO_READ[backend](str(path)))
        if not atomsList:
            raise ValueError(f"No readable structures found: {args.input}")
        atoms_list_copy = copy.deepcopy(atomsList)
    key_spec = KeySpecification()
    update_keyspec_from_kwargs(key_spec, vars(args))
    model = load_tace(
        args.model,
        args.device,
        strict=True,
        use_ema=args.ema,
        dtype=args.dtype,
        conv_weights=args.conv_weights,
    )
    print(f"Number of parameters: {num_params(model)}")
    max_neighbors = model.get_max_neighbors()
    cutoff = model.get_cutoff()
    element = model.get_torch_element()
    target_property = model.get_target_property()
    embedding_property = model.get_embedding_property()
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # Build metrics
    if args.test == 1:
        metrics: Dict = build_metrics("test", target_property)
        for m in metrics.values():
            m.to(args.device)

    # Dataset
    training = (
        True if args.test else False
    )  # test which means your should extra provide label
    if not graph_input:
        dataset = [
            from_atoms(
                element,
                atoms,
                cutoff,
                max_neighbors="inf" if max_neighbors is None else max_neighbors,
                keyspec=key_spec,
                target_property=target_property,
                embedding_property=embedding_property,
                neighborlist_backend=args.nl_backend,
            )
            for atoms in check_keys(
                atomsList, target_property, key_spec, embedding_property, training
            )
        ]
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    preds, ptrs, edge_batches = [], [], []
    has_edge_property = any(
        PROPERTIES[p]["scope"] == "per-edge" for p in target_property
    )
    start_time = time.time()

    # Run inference
    for batch in tqdm(dataloader):
        if graph_input:
            for graph in batch.to_data_list():
                atoms_list_copy.append(
                    ase.Atoms(
                        numbers=graph.atomic_numbers.cpu().numpy(),
                        positions=graph.positions.cpu().numpy(),
                        cell=graph.lattice.reshape(3, 3).cpu().numpy(),
                        pbc=graph.pbc.reshape(3).cpu().numpy(),
                    )
                )
            batch.apply(
                lambda value: (
                    value.to(dtype=torch.float64)
                    if isinstance(value, torch.Tensor) and value.is_floating_point()
                    else value
                )
            )
        batch.to(args.device)
        if args.test == 1:
            batch = shift_energy_labels(batch)
        if graph_input:
            batch.node_type = element.z2idx(batch.atomic_numbers)
        for p in target_property:
            for requires_grad_p in PROPERTIES[p]["requires_grad_with"]:
                if requires_grad_p in batch:
                    batch[requires_grad_p].requires_grad_(True)

        with torch.enable_grad():
            outputs = model(batch)
            if args.test == 1:
                update_metrics(metrics, "test", outputs, batch, target_property)

            preds.append(
                {
                    k: v.detach().cpu() if isinstance(v, torch.Tensor) else None
                    for k, v in outputs.items()
                }
            )
            ptrs.append(batch.ptr.cpu())
            edge_batches.append(
                batch.batch[batch.edge_index[0]].cpu() if has_edge_property else None
            )

    if graph_input:
        dataset.close()
    print(
        f"Inference finished in {time.time() - start_time:.2f} s "
        f"(batch_size={args.batch_size})"
    )

    if args.device == "cuda" and torch.cuda.is_available():
        print(f"Device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    else:
        print(f"Device name: {args.device.upper()}")

    if args.test == 1:
        # Print metrics
        print("\n====== Evaluation Metrics ======")
        for k, v in metrics.items():
            print(f"{k}: {v.compute().item():.4f}")

    # Assign predictions back to atoms in the same order as atomsList
    pred_atoms_list = []
    structure_index = 0  # global counter across all batches
    for pred, ptr, edge_batch in zip(preds, ptrs, edge_batches):
        n_structures = len(ptr) - 1
        for i in range(n_structures):
            start, end = ptr[i], ptr[i + 1]
            atoms_i = atoms_list_copy[structure_index]
            for p in target_property:
                p_scope = PROPERTIES[p]["scope"]
                p_rank = PROPERTIES[p]["rank"]
                if p_scope == "per-system":
                    if p_rank == 0:
                        atoms_i.info[f"TACE_{p}"] = pred[p][i].item()
                    else:
                        atoms_i.info[f"TACE_{p}"] = (
                            pred[p][i].detach().cpu().numpy().reshape(-1)
                        )
                elif p_scope == "per-atom":
                    atoms_i.arrays[f"TACE_{p}"] = (
                        pred[p][start:end].detach().cpu().numpy().reshape(-1, 3**p_rank)
                    )
                elif p_scope == "per-edge":
                    atoms_i.info[f"TACE_{p}"] = (
                        pred[p][edge_batch == i].detach().cpu().numpy().reshape(-1)
                    )
                elif p_scope == "per-pair":
                    pair_counts = (ptr[1:] - ptr[:-1]).square()
                    pair_start = int(pair_counts[:i].sum())
                    pair_end = pair_start + int(pair_counts[i])
                    blocks = pred[p][pair_start:pair_end].detach().cpu()
                    atoms_i.info[f"TACE_{p}"] = blocks.numpy()
                else:
                    atoms_i.info[f"TACE_{p}"] = (
                        pred[p][i].detach().cpu().numpy().reshape(-1)
                    )
            if args.scalar_descriptor == 1 and "scalar_descriptor" in pred:
                atoms_i.arrays["TACE_scalar_descriptor"] = (
                    pred["scalar_descriptor"][start:end].detach().cpu().numpy()
                )

            pred_atoms_list.append(atoms_i)
            structure_index += 1  # move to next structure

    ase.io.write(args.output, pred_atoms_list, format="extxyz")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
