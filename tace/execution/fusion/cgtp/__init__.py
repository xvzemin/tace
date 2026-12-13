################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Match CGTP layers to the joint training plan."""

TASKS = {"joint_training"}


def matches(model, *, task):
    """Check the live representation for joint E/F/S training."""
    from tace.models.spherical.representation import NodeRepresentation

    from ..matching import spherical_release_representation

    if type(spherical_release_representation(model)) is not NodeRepresentation:
        return False
    from .model import validate

    validate(model)
    return True


def optimize(model, *, compile_joint=False):
    """Convert the supported model with the joint CGTP schedule."""
    from .model import CgtpTrainingModel

    return CgtpTrainingModel.from_tace(model, compile_joint=compile_joint)


def __getattr__(name):
    if name == "CgtpTrainingModel":
        from .model import CgtpTrainingModel

        return CgtpTrainingModel
    if name == "register_runtime_ops":
        from .registration import register_runtime_ops

        return register_runtime_ops
    if name == "GradientWorkspace":
        from ...training.workspace import GradientWorkspace

        return GradientWorkspace
    raise AttributeError(name)


__all__ = ["CgtpTrainingModel", "GradientWorkspace", "register_runtime_ops"]
