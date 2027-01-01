################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import os
from pathlib import Path
from string import ascii_letters
from typing import Dict, Optional

import numpy as np
import torch

CACHE_DIR = Path.home() / ".cache" / "tace"

BOOL = {
    0: False,
    1: True,
    "f": False,
    "t": True,
    "false": False,
    "true": True,
    "False": False,
    "True": True,
}

DTYPE = {
    None: None,
    16: torch.float16,
    32: torch.float32,
    64: torch.float64,
    "16": torch.float16,
    "32": torch.float32,
    "64": torch.float64,
    "half": torch.float16,
    "single": torch.float32,
    "double": torch.float64,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    # Lightning true precision modes: model parameters use this dtype.
    "16-true": torch.float16,
    "bf16-true": torch.bfloat16,
    "32-true": torch.float32,
    "64-true": torch.float64,
    # Lightning mixed precision keeps model parameters in float32.
    "16-mixed": torch.float32,
    "bf16-mixed": torch.float32,
    # Transformer Engine weight/fallback dtypes used by Lightning.
    "transformer-engine": torch.bfloat16,
    "transformer-engine-float16": torch.float16,
    torch.float16: torch.float16,
    torch.bfloat16: torch.bfloat16,
    torch.float32: torch.float32,
    torch.float64: torch.float64,
}


def is_rank_0():
    """Return whether the current process is rank zero or runs without DDP."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    if "RANK" in os.environ:
        return int(os.environ["RANK"]) == 0
    return all(
        int(os.environ.get(name, 0)) == 0
        for name in (
            "NODE_RANK",
            "GROUP_RANK",
            "LOCAL_RANK",
            "SLURM_PROCID",
            "JSM_NAMESPACE_RANK",
        )
    )


def training_devices(cfg):
    """Resolve Lightning's local training devices before Trainer.fit starts."""
    from lightning.pytorch.accelerators import CUDAAccelerator

    trainer = cfg.get("trainer", {})
    accelerator = trainer.get("accelerator", "auto")
    if accelerator == "cpu" or (
        accelerator == "auto" and not CUDAAccelerator.is_available()
    ):
        return ["cpu"]
    if accelerator not in ("auto", "gpu", "cuda"):
        raise ValueError("TACE training requires CPU or CUDA for float64 geometry.")
    devices = trainer.get("devices", "auto")
    indices = CUDAAccelerator.parse_devices(-1 if devices == "auto" else devices)
    if not indices:
        raise ValueError("Select at least one training device with trainer.devices.")

    # LOCAL_RANK indexes the selected list, not the visible CUDA ordinal.
    if len(indices) > 1:
        local_rank = os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID"))
        if local_rank is not None:
            indices = [indices[int(local_rank)]]
        elif torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_world_size() > 1:
                indices = [indices[torch.distributed.get_rank() % len(indices)]]
        elif int(os.environ.get("WORLD_SIZE", 1)) > 1:
            indices = [indices[int(os.environ.get("RANK", 0)) % len(indices)]]
    return [f"cuda:{index}" for index in indices]


def resolve_device(device=None) -> torch.device:
    """Select the execution device for FP64 geometry and model evaluation."""
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    if device.type == "mps":
        raise ValueError(
            "TACE requires FP64 geometry; use CPU on macOS because MPS does not support float64."
        )
    return device


LETTERS = list(ascii_letters)[3:]

ACCELERATION_ENV = {
    "eqx": "TACE_USE_EQX",
    "luna": "TACE_USE_LUNA",
    "oeq": "TACE_USE_OEQ",
    "cue": "TACE_USE_CUE",
}

EXECUTION_MODES = ("auto", "eager", "compile", "fused")
RUNTIME_ENV = frozenset(
    {
        *ACCELERATION_ENV.values(),
        "TACE_EXECUTION",
        "TACE_USE_TF32",
        "TACE_ALLOW_UNSUPPORTED_ELEMENTS",
    }
)

# Internal switches for kernel comparisons; normal use follows TACE_USE_EQX.
EQX_KERNELS = {"conv": True, "product": True, "linear": True}


def execution_mode(execution: str | None = None) -> str:
    """Resolve the requested model execution mode independently of operator backends."""
    if execution is None:
        execution = os.environ.get("TACE_EXECUTION", "auto")
    if execution not in EXECUTION_MODES:
        raise ValueError(
            f"Invalid TACE_EXECUTION={execution!r}; expected one of {', '.join(EXECUTION_MODES)}."
        )
    return execution


def set_tf32(*, training: bool = False, matmul: str | None = None) -> None:
    """Configure TF32, defaulting to enabled only for training."""
    from tace.utils.precision import resolve_precision

    resolve_precision({"dtype": {"matmul": matmul}}, training=training).apply()


def set_env(cfg: Dict):
    env = cfg.get("misc", {}).get("env", {})
    execution_mode(env.get("TACE_EXECUTION"))
    for k, v in env.items():
        if not isinstance(v, str):
            raise TypeError(
                f"Environment variable {k!r} must have a string value, "
                f"got {type(v).__name__}. Quote the value in the YAML file."
            )
        os.environ[k] = v


def set_global_seed(cfg: Dict) -> None:
    """Seed NumPy and PyTorch using the training configuration."""
    seed = cfg["misc"].get("global_seed", 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logging.info("Global seed: %s", seed)
    logging.info("Split seed: %s", cfg["dataset"].get("split_seed", 42))


def enable_acceleration(
    *,
    enable_oeq: bool = False,
    enable_cue: bool = False,
    enable_eqx: bool | None = None,
    enable_luna: bool = False,
    force: bool = False,
) -> None:
    """
    Enable accelerations, preserving existing settings unless forced.
    """
    enabled_accelerations = {
        "oeq": enable_oeq,
        "cue": enable_cue,
        "eqx": enable_eqx,
        "luna": enable_luna,
    }
    for name, enabled in enabled_accelerations.items():
        if enabled or force or (name == "eqx" and enabled is not None):
            os.environ[ACCELERATION_ENV[name]] = "1" if enabled else "0"


def acceleration_enabled(name: str, *, kernel: Optional[str] = None) -> Optional[bool]:
    try:
        env_name = ACCELERATION_ENV[name.lower()]
    except KeyError as e:
        options = ", ".join(ACCELERATION_ENV)
        raise ValueError(
            f"Unknown TACE acceleration {name!r}; expected one of: {options}"
        ) from e
    value = os.environ.get(env_name)
    if value is None and name.lower() == "eqx":
        if kernel == "conv" and os.environ.get("TACE_USE_LUNA") == "1":
            return False
        value = "1"
    if value is None:
        return None
    if name.lower() == "eqx" and value == "1":
        return kernel is None or EQX_KERNELS[kernel]
    return value == "1"


def eqx_backend(kernel: str) -> str:
    """Return the installed EQX provider for a TACE operator."""
    from equivariantx.ops import config

    return (
        config.DEFAULT_BACKEND
        if acceleration_enabled("eqx", kernel=kernel)
        else "torch"
    )


def select_acceleration(*backends: str, kernel: Optional[str] = None) -> Optional[str]:
    """Select an enabled backend in EQX, LunaEquivariance, OEQ, CUEQ order."""
    return next(
        (
            name
            for name in ACCELERATION_ENV
            if name in backends and acceleration_enabled(name, kernel=kernel)
        ),
        None,
    )
