################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Execution planning for TACE models."""

__all__ = ["optimize"]


def optimize(model, *, loss_fn=None):
    """Select an execution plan for a TACE model on its current device.

    Parameters
    ----------
    model : torch.nn.Module
        TACE property model with its target properties and training mode set.
    loss_fn : torch.nn.Module, optional
        Training objective for joint prediction and differentiation.

    Returns
    -------
    torch.nn.Module
        Executable model. Its ``execution_plan`` describes the selected operations.

    Examples
    --------
    >>> from tace import optimize
    >>> from tace.lightning import load_tace
    >>> model = load_tace("TACE-OAM-L", device="cpu")  # doctest: +SKIP
    >>> model = optimize(model.eval())  # doctest: +SKIP
    >>> print(model.execution_plan)  # doctest: +SKIP
    """
    from .planner import prepare

    return prepare(model, loss_fn=loss_fn)
