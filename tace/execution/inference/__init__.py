################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Inference targets for TACE models."""

from tace.utils.env import execution_mode


def prepare_inference(model, *, execution=None):
    """Apply an explicitly requested prediction graph or CUDA execution plan."""
    from tace.models.adapter import TensorModel

    mode = execution_mode(execution)
    if mode in ("auto", "eager") or hasattr(model, "compiled_model"):
        return model
    from ..compile.wrapper import CompileTensorModel, as_compile_tensor_model

    if mode == "compile" and isinstance(model, CompileTensorModel):
        return model
    if type(model) is not TensorModel or model.lmp:
        raise ValueError(f"TACE_EXECUTION={mode} requires a TACE TensorModel.")
    if mode == "compile":
        return as_compile_tensor_model(model)
    from ..planner import prepare

    return prepare(model.eval(), execution=mode)
