################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Choose direct evaluation or bounded CUDA Graph replay for frozen potentials."""

from threading import get_ident

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from tace.models.adapter import TensorModel

from ..fusion.matching import custom_forward
from ..replay import ReplayTrial
from .torch import ReplayPotential


class AdaptiveInference(TensorModel):
    """Evaluate a frozen TACE model and reuse a profitable shape bucket."""

    @classmethod
    def wrap(cls, model):
        result = cls.__new__(cls)
        result.__dict__ = model.__dict__.copy()
        result.trial = result.pending_key = None
        return result

    def __getstate__(self):
        return dict(super().__getstate__(), trial=None, pending_key=None)

    def _apply(self, fn, recurse=True):
        self.trial = self.pending_key = None
        return super()._apply(fn, recurse)

    def eager_model(self):
        eager = TensorModel.__new__(TensorModel)
        eager.__dict__ = dict(self.__dict__, trial=None, pending_key=None)
        return eager

    def forward(self, data):
        if (
            torch.compiler.is_compiling()
            or torch.jit.is_tracing()
            or get_proxy_mode() is not None
            or self.training
            or self.lmp
            or custom_forward(self)
            or not torch.cuda.is_available()
            or torch.is_autocast_enabled("cuda")
            or torch.cuda.is_current_stream_capturing()
            or torch.is_inference_mode_enabled()
            or "edge_pair_rows" in data
            or "edge_pair_inverse" in data
            or any(
                data.get(k) is None
                for k in (
                    "positions",
                    "ptr",
                    "batch",
                    "lattice",
                    "edge_index",
                    "edge_shifts",
                )
            )
        ):
            return super().forward(data)
        positions, edges = data["positions"], data["edge_index"]
        n, e = len(positions), edges.size(1)
        from ..memory import compact_forward, workspace

        plan, budget = workspace(self, data)
        if budget:
            self.trial = self.pending_key = None
            return compact_forward(self, data, plan, budget)
        if (
            not positions.is_cuda
            or positions.requires_grad
            or data["lattice"].requires_grad
            or not 0 < n <= 1024
            or not 0 < e <= 65536
            or data["edge_shifts"].dtype not in (torch.int32, torch.int64)
        ):
            return super().forward(data)
        # Force evaluation enables gradients in place. Keep the caller's
        # tensor reusable across direct calls and replay, without copying it.
        data = dict(data.items(), positions=positions.detach())
        stream = torch.cuda.current_stream(positions.device)
        key = (
            positions.device,
            stream.cuda_stream,
            get_ident(),
            n,
            (e - 1).bit_length(),
            len(data["ptr"]),
            self.get_fidelity_idx(),
            tuple(self.get_target_property()),
            self.get_model_dtype(),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        if self.trial is not None and not self.trial.accepts(key, e):
            if self.pending_key != key:
                self.pending_key = key
                return super().forward(data)
            self.trial = None
        self.pending_key = None
        if self.trial is None:
            self.trial = InferenceTrial(self, key)
        if self.trial.disabled:
            return super().forward(data)
        return self.trial.evaluate(data, stream)


class InferenceTrial(ReplayTrial):
    def __init__(self, model, key):
        super().__init__(model=model, signature=key[3:], source=__file__)
        self.key = key
        self.disabled = False
        self.eager = model.eager_model()
        self.runner = None

    def accepts(self, key, edges):
        return self.key == key and (
            self.runner is None or edges < self.runner.capacity[1]
        )

    def evaluate(self, data, stream):
        replay = self.prefer_alternate()
        if not replay and self.times is not None:
            self.disabled = True
            self.runner = None
            return self.eager(data)
        if replay and self.runner is None:
            self.runner = ReplayPotential(self.eager)
            self.runner.properties = self.properties
        end = self.start(replay, stream)
        if replay:
            result = self.runner(data)
            if self.runner.program is None:
                self.disabled = True
                self.runner = None
            result = {**self.empty, **result}
        else:
            result = self.eager(data)
            self.properties = tuple(k for k, v in result.items() if v is not None)
            self.empty = dict.fromkeys(result)
            if not set(self.properties) <= {
                "energy",
                "node_energy",
                "virials",
                "forces",
                "stress",
                "descriptors",
                "scalar_descriptor",
            }:
                self.disabled = True
        if end is not None:
            end.record(stream)
        return result
