################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Plan TACE execution from the live module structure."""

import logging
import sys
from dataclasses import replace
from importlib import import_module

import torch

from equivariantx.ops import resolve_backend
from tace.utils.env import acceleration_enabled, execution_mode

from .fusion.common import shared_parameter_copy
from .fusion.matching import (
    custom_forward,
    customized_codegen,
    customized_message_codegen,
)
from .plan import ExecutionPlan, Region

WHOLE_MODEL_SCHEDULES = (
    "quadratic",
    "mixture",
    "rotary",
    "cgtp",
    "multipole",
)


_KERNEL_MODULES = frozenset(
    f"{__package__}.fusion.{name}"
    for name in (
        "interactions",
        "products",
        "cartesian",
        "local",
        "magnetic",
        "rotary.regional",
    )
)


def _regional_choice(path, backend, reason, lower=None):
    provenance = "already_regional" if lower is None else "regional"
    return Region(path, backend, reason, lower, provenance, f"eqx_{backend}")


def _select_region(path, module, rule, *, backend, task, host_provider=None):
    old = getattr(module, "_tace_execution_regional_provider", None)
    if old is not None:
        if old[0] == backend:
            return _regional_choice(path, backend, old[1])
        if custom_forward(module, recursive=True):
            raise ValueError(
                f"Cannot retarget {path}: customized forward or hooks may depend on its current schedule. Use the original host model."
            )
    elif any(type(m).__module__ in _KERNEL_MODULES for m in module.modules()):
        # Manually lowered blocks and pre-receipt pickles lack a reliable
        # record of which overrides belong to the planner.
        raise ValueError(
            f"Cannot identify the installed provider at {path}; re-plan from the original host model."
        )
    lower, detail = rule(module, backend=backend, task=task)
    if old is not None and lower is None:
        raise ValueError(
            f"Cannot retarget {path} from {old[0]} to {backend}: {detail}. Use the original host model."
        )
    if lower is not None:
        return _regional_choice(path, backend, detail, lower)
    provider = host_provider(module) if host_provider is not None else None
    return Region(
        path,
        "native",
        detail,
        provenance="host_selected" if provider else "host_fallback",
        provider=provider,
    )


def release_schedule(model, *, task="inference"):
    """Return the first whole-model schedule supporting the task and architecture."""
    host = getattr(model, "readout_fn", None)
    rep = getattr(host, "representation", None)
    if not isinstance(rep, torch.nn.Module):
        return None, "Whole-model schedules require a TACE property adapter."
    if getattr(rep, "_tace_execution_regional", False):
        return None, "Keep the existing regional execution plan."
    reason = f"No matching whole-model schedule for {task}."
    for name in WHOLE_MODEL_SCHEDULES:
        if (name == "multipole") != hasattr(host, "llr"):
            continue
        package = import_module(f".fusion.{name}", __package__)
        if task not in package.TASKS:
            continue
        try:
            if not package.matches(model, task=task):
                continue
        except (ValueError, AttributeError) as error:
            reason = str(error)
            continue
        if custom_forward(rep, recursive=True):
            return None, "Preserve the host's customized node representation."
        return name, "Matched the whole-model architecture and task."
    return None, reason


def plan(model, *, task=None, backend=None, regional_only=False):
    """Inspect a loaded TACE model without changing its execution.

    Parameters
    ----------
    model : torch.nn.Module
        Loaded TACE property adapter, placed on its execution device.
    task : {None, "inference", "training", "joint_training", "lammps"}
        By default use the module's current training mode. Joint training
        selects the specialized E/F/S adapter. LAMMPS selects the frozen
        single-rank ML-IAP export.
    backend : {None, "torch", "cuda"}
        EQX implementation. CPU models use Torch by default.
    regional_only : bool, optional
        Match individual regions instead of replacing the whole architecture.
        Available for inference and ordinary training on an eager host model.
    """
    rep = getattr(getattr(model, "readout_fn", None), "representation", None)
    if not isinstance(rep, torch.nn.Module) or not all(
        hasattr(rep, name) for name in ("interactions", "products")
    ):
        raise ValueError("No execution plan: expected a TACE property adapter.")
    task = ("training" if model.training else "inference") if task is None else task
    if task not in {"training", "inference", "joint_training", "lammps"}:
        raise ValueError(f"Unknown execution task: {task!r}")
    if regional_only and task not in {"training", "inference"}:
        raise ValueError(f"{task} requires a whole-model schedule")
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    automatic = backend is None
    backend = resolve_backend(backend, device)
    if backend == "cuda" and device.type != "cuda":
        raise ValueError("Move the model to CUDA before selecting the CUDA backend.")
    if task == "joint_training" and backend != "cuda":
        raise ValueError("The specialized joint-training schedule requires CUDA.")
    from .fusion.heads import pair_interaction_region, property_regions

    # The ordinary eager recipes replace node execution, not the host heads.
    # Frozen ML-IAP exports and joint E/F/S programs own their output graph:
    # their deployed heads cannot be inferred from modules in the eager source.
    heads = (
        tuple(property_regions(model.readout_fn))
        if task in {"inference", "training"}
        else ()
    )
    if customized_codegen(model) or customized_message_codegen(rep):
        reason = "Preserve customized execution on an e3nn generated module or its message owner."
        if task in {"joint_training", "lammps"} or getattr(
            rep, "_tace_execution_regional", False
        ):
            raise ValueError(f"Cannot rebuild this schedule. {reason}")
        return ExecutionPlan(task, backend, "regional", heads, reason)
    release, reason = (
        (None, "Requested regional execution.")
        if regional_only
        else release_schedule(model, task=task)
    )
    if task == "joint_training" and release is None:
        raise ValueError(f"No specialized joint-training schedule: {reason}")
    if task == "lammps":
        if backend != "cuda" or model.get_model_dtype() != torch.float32:
            raise ValueError("Specialized ML-IAP requires FP32 on CUDA.")
        if release is None:
            raise ValueError(
                f"No specialized ML-IAP schedule: {reason} Use mliap or aoti."
            )
    if release is not None:
        # Released GPU programs use native CUDA kernels. Honor an explicit
        # request for PyTorch on a CUDA device via the regional implementation.
        if backend == "cuda" or device.type == "cpu":
            return ExecutionPlan(task, backend, release, heads, reason)
        reason = "The released GPU schedule uses native CUDA kernels."
    specialized = tuple(
        f"{__package__}.fusion.{name}." for name in WHOLE_MODEL_SCHEDULES
    )
    if any(
        type(module).__module__.startswith(specialized)
        and type(module).__module__ not in _KERNEL_MODULES
        for module in (rep, *rep.interactions, *rep.products)
    ):
        raise ValueError(
            f"Cannot apply a regional plan to a whole-model schedule. {reason} "
            "Select the backend on the original TACE model."
        )
    from .fusion.interactions import harmonic_region
    from .fusion.linear import element_regions
    from .fusion.normalization import normalization_regions
    from .fusion.regional import block_rules, retain

    interactions, products = block_rules(
        model, backend=backend, task=task, automatic=automatic
    )
    regions = []
    opaque = set()
    for i, (interaction, product) in enumerate(
        zip(rep.interactions, rep.products, strict=True)
    ):
        for kind, module, match in (
            ("interactions", interaction, interactions),
            ("products", product, products),
        ):
            select, provider = match(module)
            if select is retain:
                opaque.add(f"{kind}.{i}")
            regions.append(
                _select_region(
                    f"{kind}.{i}",
                    module,
                    select,
                    backend=backend,
                    task=task,
                    host_provider=provider,
                )
            )
    angular = harmonic_region(rep, backend, automatic=automatic)
    if angular is not None:
        regions.append(angular)
    regions.extend(
        _regional_choice(path, backend, detail, lower)
        for path, lower, detail in element_regions(rep, backend=backend)
        if ".".join(path.split(".", 2)[:2]) not in opaque
    )
    regions.extend(
        _regional_choice(path, provider, detail, lower)
        for path, provider, lower, detail in normalization_regions(
            rep, backend=backend, automatic=automatic
        )
        if ".".join(path.split(".", 2)[:2]) not in opaque
    )
    if any(head.path == "pair_representation.interactions.0" for head in heads):
        pair = pair_interaction_region(
            model.readout_fn, backend=backend, task=task, automatic=automatic
        )
        if pair is not None:
            heads = tuple(pair if head.path == pair.path else head for head in heads)
    return ExecutionPlan(task, backend, "regional", (*regions, *heads), reason)


def enabled(*, require_kernels=True, execution=None):
    return (
        execution_mode(execution) in ("auto", "fused")
        and acceleration_enabled("eqx")
        and not any(acceleration_enabled(name) for name in ("oeq", "cue", "luna"))
        and (not require_kernels or resolve_backend() == "cuda")
    )


def supports_automatic_plan(model):
    rep = getattr(model.readout_fn, "representation", None)
    return (
        not model.lmp
        and isinstance(rep, torch.nn.Module)
        and hasattr(rep, "products")
        and hasattr(rep, "interactions")
        and not any(hasattr(layer, "conv_weights") for layer in rep.interactions)
    )


def supports_compilation(model):
    """Check the CUDA compiler, outputs and hooks before automatic graph capture."""
    from .compile import CompileTensorModel

    if (
        not torch.version.cuda
        or not supports_automatic_plan(model)
        or getattr(model, "finetune_config", None) is not None
        or custom_forward(model, recursive=True)
    ):
        return False
    try:
        CompileTensorModel._validate_compile_properties(model.readout_fn)
    except ValueError as error:
        logging.debug("Keeping eager outputs: %s", error)
        return False
    if getattr(model.readout_fn, "compile_backend", "inductor") == "inductor":
        from torch.utils._triton import has_triton

        return has_triton()
    return True


def prepare(model, *, loss_fn=None, execution=None):
    """Choose eligible whole-model or regional execution on the model device."""
    from tace.models.adapter import TensorModel

    if loss_fn is not None and not model.training:
        raise ValueError("Training with a loss requires model.train().")
    requested = execution_mode(execution)
    previous = getattr(model, "execution_plan", None)
    if isinstance(previous, ExecutionPlan) and previous.schedule != "native":
        if requested == "fused" and previous.schedule not in WHOLE_MODEL_SCHEDULES:
            raise ValueError(
                "TACE_EXECUTION=fused requires the original model weights."
            )
        return model
    aot = sys.modules.get("tace.execution.compile.aot")
    if type(model) is getattr(aot, "AOTICompiledTensorModel", None):
        model.execution_plan = ExecutionPlan(
            "inference",
            model.compile_device.type,
            "aoti",
            reason="Keep the compiled inference package.",
        )
        return model
    if not isinstance(model, TensorModel):
        raise TypeError("Expected a TACE TensorModel.")
    task = "training" if model.training else "inference"
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    if (
        device.type != "cuda"
        or not torch.version.cuda
        or not enabled(execution=requested)
        or torch.is_autocast_enabled("cuda")
        or not supports_automatic_plan(model)
    ):
        if requested == "fused":
            raise ValueError(
                "TACE_EXECUTION=fused requires a supported model on NVIDIA CUDA "
                "with native EQX kernels and no autocast."
            )
        reason = "Using the configured operators on the model device."
        model.execution_plan = ExecutionPlan(task, device.type, "native", reason=reason)
        return model
    joint = (
        model.training and release_schedule(model, task="joint_training")[0] is not None
    )
    if not joint and type(model) is not TensorModel:
        if requested == "fused":
            raise ValueError("TACE_EXECUTION=fused requires an uncompiled TensorModel.")
        model.execution_plan = ExecutionPlan(
            task, device.type, "native", reason="Keep the configured model adapter."
        )
        return model
    options = {"compile_joint": loss_fn is not None} if joint else {}
    report, result = _optimize_with_report(
        model,
        task="joint_training" if joint else task,
        require_whole=requested == "fused",
        **options,
    )
    if (
        not model.training
        and report.backend == "cuda"
        and report.schedule != "regional"
        and not any(p.requires_grad for p in model.parameters())
    ):
        from .inference.frozen import frozen_force_model

        result = frozen_force_model(result)
        if (
            type(result) is TensorModel
            and getattr(result, "_ase_frozen_force_model", False)
            and not hasattr(result.readout_fn, "les")
            and not hasattr(result.readout_fn, "llr")
            and not result.get_embedding_property()
        ):
            from .inference.adaptive import AdaptiveInference

            result = AdaptiveInference.wrap(result)
    if result is model and report.schedule == "regional":
        report = replace(report, schedule="native")
    result.execution_plan = replace(
        report, regions=tuple(replace(r, lower=None) for r in report.regions)
    )
    return result


def optimize_model(
    model, *, task=None, backend=None, regional_only=False, frozen=False, **options
):
    """Apply a whole-model or regional plan to a CUDA model."""
    from .registry import require_cuda

    require_cuda(model)
    if frozen and (
        task not in (None, "inference")
        or model.training
        or any(p.requires_grad for p in model.parameters())
    ):
        raise ValueError(
            "Frozen inference requires model.eval().requires_grad_(False)."
        )
    frozen_release = (
        frozen and backend in (None, "cuda") and not regional_only and not options
    )
    if frozen_release and getattr(model, "_ase_frozen_force_model", False):
        return model
    report, result = _optimize_with_report(
        model, task=task, backend=backend, regional_only=regional_only, **options
    )
    if (
        report.schedule == "regional"
        and result is model
        and not any(
            region.provenance == "already_regional" for region in report.regions
        )
    ):
        raise NotImplementedError(f"No execution plan applies. {report.reason}")
    if frozen_release and report.backend == "cuda" and report.schedule != "regional":
        from .inference.frozen import frozen_force_model

        return frozen_force_model(result)
    return result


def _optimize_with_report(
    model,
    *,
    task=None,
    backend=None,
    regional_only=False,
    require_whole=False,
    **options,
):
    """Match and lower the same live instance once; never accept a cached plan."""
    report = plan(model, task=task, backend=backend, regional_only=regional_only)
    if report.task == "lammps":
        raise ValueError("Use tace.execution.inference.lammps.export for ML-IAP.")
    if report.schedule != "regional":
        package = import_module(f".fusion.{report.schedule}", __package__)
        return report, package.optimize(model, **options)
    if require_whole:
        raise ValueError(
            f"TACE_EXECUTION=fused requires a whole-model CUDA plan. {report.reason}"
        )
    if options:
        raise TypeError(f"Unsupported regional schedule options: {', '.join(options)}")
    if not any(region.lower is not None for region in report.regions):
        return report, model
    result = shared_parameter_copy(model)
    rep = result.readout_fn.representation
    for region in report.regions:
        if region.lower is not None:
            original = result.get_submodule(region.module_path)
            updated = region.lower(original)
            if updated is not None and updated is not original:
                group, _, name = region.module_path.rpartition(".")
                setattr(result.get_submodule(group), name, updated)
            installed = original if updated is None else updated
            installed._tace_execution_regional_provider = (
                report.backend,
                region.reason,
            )
    from .fusion.local import configure_local_geometry

    configure_local_geometry(
        rep, explicit_cuda_training=(backend == "cuda" and report.task == "training")
    )
    if (
        backend == "cuda"
        and len(rep.interactions)
        and getattr(rep.interactions[0], "_tace_execution_paired_ictd", False)
    ):
        from .fusion.cartesian import configure_paired_cartesian

        configure_paired_cartesian(result)
    rep._tace_execution_regional = True
    return report, result
