################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
import logging
from itertools import islice
from pathlib import Path
from typing import Dict, Union

import ase.io
import torch
from torch_geometric.data import Batch

from tace.dataset.graph import from_atoms
from tace.dataset.neighbour_list import DEFAULT_NL_BACKEND, NL_BACKEND
from tace.dataset.quantity import KEYS, KeySpecification, update_keyspec_from_kwargs
from tace.execution.compile import export_aotinductor
from tace.foundations import tace_foundations
from tace.lightning import export_tace, load_tace
from tace.utils.env import enable_acceleration, resolve_device

ALLOWED_BACKEND = ["state_dict", "full_model", "aoti", "optimized"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a TACE model for eval or native torch deployment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        required=True,
        help="Model file or registered foundation model name",
    )
    parser.add_argument("-o", "--output", type=str, default=None, help="Output path")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--domains",
        action="store_true",
        help="Export a dynamic TACE package for spatially partitioned inference.",
    )
    scope.add_argument(
        "--exchange",
        action="store_true",
        help="Export a rank-local TACE package for per-layer NCCL ghost exchange.",
    )
    parser.add_argument(
        "--conv-weights", help="Frozen radial weights: spline, sample, or a YAML file"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="state_dict",
        choices=ALLOWED_BACKEND,
        help="Export format",
    )
    parser.add_argument(
        "-f",
        "--fidelity_idx",
        type=int,
        default=None,
        help="Which fidelity to compile",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "float64"],
        default=None,
        help="Model dtype",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=resolve_device().type,
        help="Load or compile device",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="Optional ASE-readable structures used to pick realistic compile shapes",
    )
    parser.add_argument(
        "--sample-index",
        type=str,
        default=":",
        help="ASE index expression for --sample",
    )
    parser.add_argument(
        "--fixed-shapes",
        action="store_true",
        help="Specialize an AOTI package for the exact graph input shapes in --sample",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size used when building sample graph inputs",
    )
    parser.add_argument(
        "--nl-backend",
        type=str,
        default=DEFAULT_NL_BACKEND,
        choices=NL_BACKEND,
        help="Neighbor-list backend for --sample",
    )
    args = parser.parse_args()
    if args.domains and (args.backend != "optimized" or args.fixed_shapes):
        parser.error("--domains requires --backend optimized and dynamic shapes")
    if args.exchange and (
        args.backend != "optimized" or args.fixed_shapes or args.sample
    ):
        parser.error(
            "--exchange requires --backend optimized and uses its own dynamic trace"
        )
    if args.fixed_shapes and (
        args.backend not in ("aoti", "optimized") or not args.sample
    ):
        parser.error("--fixed-shapes requires --backend aoti or optimized and --sample")
    if args.backend == "optimized" and (args.conv_weights or args.dtype == "float64"):
        parser.error(
            "--backend optimized requires FP32 weights and the original radial functions"
        )
    return args


def _default_aoti_output_path(model_path: str) -> str:
    path = Path(model_path)
    if str(model_path) in tace_foundations:
        return str(path.with_name(path.name + ".pt2"))
    return str(path.with_suffix(".pt2"))


def _default_state_dict_output_path(model_path: str) -> str:
    path = Path(model_path)
    return str(path.with_name(path.name + "-state_dict.pt"))


def _default_full_model_output_path(model_path: str) -> str:
    path = Path(model_path)
    return str(path.with_name(path.name + "-full_model.pt"))


def _build_sample_data(
    model: torch.nn.Module,
    sample_path: str,
    sample_index: str,
    batch_size: int,
    nl_backend: str,
    device: Union[str, torch.device],
) -> Dict[str, torch.Tensor]:
    limit = max(1, batch_size)
    index = slice(0, limit) if sample_index == ":" else sample_index
    key_spec = KeySpecification()
    update_keyspec_from_kwargs(key_spec, KEYS)
    embedding_property = model.get_embedding_property()
    if (
        "noncollinear_magnetic_forces" in model.get_target_property()
        and "initial_noncollinear_magmoms" not in embedding_property
    ):
        embedding_property.append("initial_noncollinear_magmoms")
    dataset = []
    for atoms in islice(ase.io.iread(sample_path, index=index), limit):
        dataset.append(
            from_atoms(
                model.get_torch_element(),
                atoms,
                model.get_cutoff(),
                max_neighbors=model.get_max_neighbors(),
                keyspec=key_spec,
                target_property=model.get_target_property(),
                embedding_property=embedding_property,
                training=False,
                neighborlist_backend=nl_backend,
            )
        )
    if not dataset:
        raise ValueError(f"No structures were read from {sample_path!r}.")
    batch = Batch.from_data_list(dataset).to(device)
    return {key: batch[key] for key in batch.keys()}


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    if args.backend == "aoti":
        enable_acceleration(enable_compile=True)
    elif args.backend == "optimized":
        enable_acceleration(enable_eqx=True)
    model = load_tace(
        args.model,
        args.device,
        strict=True,
        use_ema=True,
        dtype=args.dtype,
        enable_compile=args.backend == "aoti",
        **(
            {"matmul": "ieee", "target_property": ["energy", "forces", "stress"]}
            if args.backend == "optimized"
            else {}
        ),
    )
    model.reset_fidelity_idx(args.fidelity_idx)
    model.eval()
    from tace.models.sigma_reparam import fold_sigma_reparam

    fold_sigma_reparam(model)
    for param in model.parameters():
        param.requires_grad = False
    if args.conv_weights is not None:
        from tace.models.conv_weights import prepare_conv_weights

        prepare_conv_weights(model, args.conv_weights)

    sample_data = None
    if args.backend in ("aoti", "optimized") and args.sample:
        sample_data = _build_sample_data(
            model,
            args.sample,
            args.sample_index,
            args.batch_size,
            args.nl_backend,
            args.device,
        )

    if args.backend == "state_dict":
        output_path = args.output or _default_state_dict_output_path(args.model)
        export_tace(model, output_path)
        print(f"[Done] state_dict model saved to: {output_path}")
    elif args.backend == "full_model":
        output_path = args.output or _default_full_model_output_path(args.model)
        torch.save(model, output_path)
        print(f"[Done] full_model saved to: {output_path}")
    elif args.backend in ("aoti", "optimized"):
        export_graph = export_aotinductor
        if args.backend == "optimized":
            from tace.execution.inference.torch import export as export_graph
        elif args.conv_weights is None and torch.device(args.device).type == "cuda":
            from tace.execution.inference import prepare_export

            model, export_graph = prepare_export(model, export_graph)

        output_path = args.output or _default_aoti_output_path(args.model)
        mode = "domains" if args.domains else "exchange" if args.exchange else None
        if mode and not args.output:
            path = Path(output_path)
            output_path = str(path.with_name(path.stem + "-" + mode + ".pt2"))
        output_path = export_graph(
            model,
            output_path,
            sample_data=sample_data,
            fixed_shapes=args.fixed_shapes,
            **({mode: True} if mode else {}),
        )
        target = "rank-local exchange" if args.exchange else "graph"
        print(f"[Done] AOTInductor {target} model saved to: {output_path}")
    else:
        raise ValueError(
            f"Unsupported backend '{args.backend}'. One of {ALLOWED_BACKEND} is available."
        )


if __name__ == "__main__":
    main()
