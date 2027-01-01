################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""LAMMPS deployment helpers."""

from ...registry import require_cuda


def export_distributed(model, output):
    """Export an eager GPU ML-IAP loader with TACE's original MPI halo exchange.

    Parameters
    ----------
    model : torch.nn.Module
        Eager TACE model. Each ML-IAP rank selects its CUDA device at execution.
    output : str or pathlib.Path
        Destination of the ML-IAP loader.
    """
    from .distributed import export_distributed as save

    return save(model, output)


def export(model, output, *, capacity=True, aoti_package=None):
    """Export an ML-IAP force model with local and distributed CUDA schedules.

    Parameters
    ----------
    model : torch.nn.Module
        A CUDA TACE-L, TACE-7M or TECE-RRA model.
    output : str or pathlib.Path
        Destination of the ML-IAP loader.
    capacity : bool, optional
        Prefer capacity over throughput. Multiple ranks exchange features
        between layers and can process owned receivers in tiles.
    aoti_package : str or pathlib.Path, optional
        Destination of the compiled force graph.
    """
    from tace.execution.planner import plan
    from tace.execution.released import export_lammps

    require_cuda(model)
    schedule = plan(model, task="lammps", backend="cuda").schedule
    return export_lammps(
        schedule, model, output, capacity=capacity, aoti_package=aoti_package
    )
