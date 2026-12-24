################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
import logging
from pathlib import Path

import torch

from tace import load_tace
from tace.execution.compile import export_lammps_aotinductor
from tace.utils.env import execution_mode, resolve_device

SINGLE_RANK_BACKENDS = ("optimized", "optimized-throughput")
REGIONAL_MPI = "regional-mpi"
ALLOWED_BACKEND = ["auto", "mliap", "aoti", REGIONAL_MPI, *SINGLE_RANK_BACKENDS]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a TACE model for LAMMPS MLIAP.",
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
    parser.add_argument(
        "--conv-weights", help="Frozen radial weights: spline, sample, or a YAML file"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=ALLOWED_BACKEND,
        help=(
            "Use single-rank optimized-throughput when supported, otherwise "
            "EQX + AOTI. Select aoti explicitly for MPI."
        ),
    )
    parser.add_argument(
        "--aoti-package",
        type=str,
        default=None,
        help="Output .pt2 path for compiled backends",
    )
    parser.add_argument(
        "-f",
        "--fidelity_idx",
        type=int,
        default=None,
        help="Which fidelity to export",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "float64"],
        default=None,
        help="Model dtype",
    )
    parser.add_argument(
        "--device", type=str, default=resolve_device().type, help="Load device"
    )
    return parser.parse_args()


def _default_mliap_output_path(model_path: str) -> str:
    path = Path(model_path)
    return str(path.with_name(path.name + "-lammps_mliap.pt"))


def _default_aoti_output_path(model_path: str) -> str:
    path = Path(model_path)
    return str(path.with_name(path.name + "-lammps_aoti.pt"))


def _default_aoti_package_path(model_path: str) -> str:
    path = Path(model_path)
    return str(path.with_name(path.name + "-lammps_aoti.pt2"))


def select_backend(backend, model, device):
    """Select the single-rank throughput package for matching CUDA architectures."""
    if backend != "auto":
        return backend
    from tace.execution.planner import enabled, release_schedule

    mode = execution_mode()
    if mode == "eager":
        return "mliap"
    if mode == "compile":
        return "aoti"
    if (
        torch.device(device).type == "cuda"
        and model.get_model_dtype() == torch.float32
        and enabled()
        and release_schedule(model, task="lammps")[0]
    ):
        return "optimized-throughput"
    if mode == "fused":
        raise ValueError(
            "TACE_EXECUTION=fused requires a matching single-rank FP32 CUDA LAMMPS plan."
        )
    return "aoti"


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    if args.backend == "auto" and execution_mode() == "eager":
        args.backend = "mliap"
    if args.backend in ("mliap", REGIONAL_MPI) and args.aoti_package is not None:
        raise ValueError("An eager LAMMPS loader does not produce a .pt2 package.")
    if args.backend in SINGLE_RANK_BACKENDS:
        if torch.device(args.device).type != "cuda" or args.dtype == "float64":
            raise ValueError("The single-rank TACE package requires FP32 on CUDA.")
        args.dtype = "float32"
    compiled = args.backend not in ("mliap", REGIONAL_MPI)
    model = load_tace(
        args.model,
        args.device,
        strict=True,
        use_ema=True,
        dtype=args.dtype,
        execution="compile" if compiled else "eager",
    )
    model.reset_fidelity_idx(args.fidelity_idx)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    if args.conv_weights is not None:
        from tace.models.conv_weights import prepare_conv_weights

        prepare_conv_weights(model, args.conv_weights)

    args.backend = select_backend(args.backend, model, args.device)
    logging.info("LAMMPS backend: %s", args.backend)

    if args.backend == REGIONAL_MPI:
        from tace.execution.inference.lammps import export_distributed

        path = export_distributed(
            model, args.output or f"{args.model}-{REGIONAL_MPI}.pt"
        )
        print(f"[Done] Distributed TACE ML-IAP loader saved to: {path}")
        return

    if args.backend in SINGLE_RANK_BACKENDS:
        from tace.execution.inference.lammps import export

        logging.info("Single-rank export. For MPI, select --backend aoti.")
        path = export(
            model,
            args.output or f"{args.model}-{args.backend}.pt",
            capacity=args.backend == "optimized",
            aoti_package=args.aoti_package,
        )
        print(f"[Done] Single-rank TACE ML-IAP loader saved to: {path}")
        return

    try:
        from tace.interface.lammps import TACEAOTILammpsCalc, TACELammpsCalc
    except ImportError as exc:
        raise RuntimeError("LAMMPS export requires the LAMMPS Python package.") from exc

    if args.backend == "mliap":
        model.lmp = True
        lammps_model = TACELammpsCalc(model)
        output_path = args.output or _default_mliap_output_path(args.model)
        torch.save(lammps_model, output_path)
        print(f"[Done] LAMMPS MLIAP model saved to: {output_path}")
    elif args.backend == "aoti":
        package_path = args.aoti_package or _default_aoti_package_path(args.model)
        package_path = export_lammps_aotinductor(model, package_path)
        lammps_model = TACEAOTILammpsCalc(
            package_path=package_path,
            atomic_numbers=model.get_atomic_numbers(),
            cutoff=model.get_cutoff(),
            dtype=model.get_model_dtype(),
        )
        output_path = args.output or _default_aoti_output_path(args.model)
        torch.save(lammps_model, output_path)
        print(f"[Done] LAMMPS AOTInductor package saved to: {package_path}")
        print(f"[Done] LAMMPS MLIAP loader saved to: {output_path}")
    else:
        raise ValueError(
            f"Unsupported backend '{args.backend}'. One of {ALLOWED_BACKEND} is available."
        )


if __name__ == "__main__":
    main()
