################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""CUDA Graph execution for stateless tensor programs."""

import logging
from collections.abc import Sequence
from contextlib import contextmanager
from functools import lru_cache
from statistics import median
from threading import get_ident

import torch


class ReplayTrial:
    """Time real calls on their current stream without running extra steps."""

    def __init__(self, samples=3, *, model=None, signature=None, source=None):
        self.samples = samples
        self.events = [[], []]
        self.times = None
        self.path = None
        if model is not None:
            parameter = next(model.parameters(), None)
            if parameter is not None and parameter.is_cuda:
                from equivariantx.ops.common.cuda.tuning import source_key, timing_path
                from tace.utils.env import CACHE_DIR

                architecture = tuple(
                    (k, p.shape, p.dtype) for k, p in model.named_parameters()
                )
                key = (
                    source_key(__file__),
                    source_key(source or __file__),
                    type(model),
                    architecture,
                    signature,
                )
                self.path = timing_path(parameter.device, key, directory=CACHE_DIR)

    def start(self, alternate, stream=None):
        if self.times is not None:
            return None
        events = self.events[int(alternate)]
        if len(events) > self.samples:
            return None
        begin, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        events.append((begin, end))
        begin.record(stream)
        return end

    def prefer_alternate(self):
        if self.times is None:
            if self.path and len(self.events[0]) == 1 and not self.events[1]:
                from equivariantx.ops.common.cuda.tuning import read_timings

                saved = read_timings(self.path, ("direct", "replay"))
                if saved and len(saved) == 2:
                    self.times = saved["direct"], saved["replay"]
                    self.events = ()
                    self.use_replay = self.times[1] < 0.97 * self.times[0]
                    return self.use_replay
            if len(self.events[0]) <= self.samples:
                return False
            if len(self.events[1]) <= self.samples or not self.events[1][-1][1].query():
                return True
            # Ignore initialization and the first capture in each series.
            self.times = tuple(
                median(start.elapsed_time(end) for start, end in group[1:])
                for group in self.events
            )
            self.events = ()
            self.use_replay = self.times[1] < 0.97 * self.times[0]
            if self.path:
                from equivariantx.ops.common.cuda.tuning import write_timings

                write_timings(self.path, dict(zip(("direct", "replay"), self.times)))
            logging.debug(
                "CUDA median: direct %.3f ms, replay %.3f ms. Selected %s.",
                *self.times,
                "replay" if self.use_replay else "direct",
            )
        return self.use_replay


@lru_cache
def hessian_stream(device, thread):
    return torch.cuda.Stream(device=device)


@contextmanager
def hessian_evaluation(model, device):
    """Keep the force trace and its repeated derivatives on one capture stream."""
    from .released import is_released

    if (
        device.type != "cuda"
        or not is_released(model)
        or torch.is_autocast_enabled("cuda")
        or torch.cuda.is_current_stream_capturing()
    ):
        yield False
        return
    original = torch.cuda.current_stream(device)
    stream = hessian_stream(device, get_ident())
    stream.wait_stream(original)
    try:
        with torch.cuda.stream(stream):
            yield True
    finally:
        original.wait_stream(stream)


def replay_hessian(apply, positions):
    """Reuse one coordinate VJP on the stream owning this batch's force tape."""
    from equivariantx.ops.common.cuda.graph import retain_constants

    direction = torch.zeros_like(positions).unsqueeze(0)
    graph = torch.cuda.CUDAGraph()
    constants = {}
    with retain_constants(constants):
        apply(direction)
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            response = apply(direction)
        finally:
            graph.capture_end()

    def sweep(directions):
        result = torch.empty_like(directions)
        for probe, row in zip(directions, result):
            direction[0].copy_(probe)
            graph.replay()
            row.copy_(response[0])
        return result

    # Some registered operators materialize immutable lookup tables at capture.
    sweep.constants = constants
    return sweep


def replay_capacity(value):
    """Return a single atom/edge capacity or a sorted tuple of fixed capacities."""

    def sequence(x):
        return isinstance(x, Sequence) and not isinstance(x, (str, bytes))

    def valid(x):
        return (
            sequence(x)
            and len(x) in (2, 3)
            and all(type(n) is int for n in x)
            and x[0] > 0
            and x[1] >= 0
            and (len(x) == 2 or x[2] > 0)
        )

    if valid(value):
        return tuple(value)
    if sequence(value) and len(value) and all(valid(v) and len(v) == 3 for v in value):
        return tuple(
            sorted({tuple(v) for v in value}, key=lambda v: (v[0] + v[1], v[0], v[2]))
        )
    raise ValueError(
        "replay_bucket requires [max_atoms, max_edges, optional max_graphs] or a "
        "nonempty list of triples, with positive atoms and graphs and nonnegative edges."
    )


class ReplayContext:
    """Thread, stream and precision settings of a CUDA runner."""

    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device)
        self.device = self.stream.device
        self.thread = get_ident()
        self.tf32 = (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        self.check()

    def check(self):
        if (
            get_ident() != self.thread
            or torch.cuda.current_stream(self.device) != self.stream
        ):
            raise ValueError(
                "Use the thread and CUDA stream on which replay was created."
            )
        if torch.is_autocast_enabled("cuda") or self.tf32 != (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        ):
            raise ValueError(
                "Replay requires unchanged TF32 settings and no CUDA autocast."
            )


class TensorProgramReplay:
    """Replay a deterministic CUDA tensor program at one input signature.

    Parameters
    ----------
    runner : callable
        Capture-safe tensor program. AOTI runners must be single-threaded.
    inputs : tuple of torch.Tensor
        CUDA input tensors with fixed shapes and strides.
    context : ReplayContext, optional
        Existing execution context for the runner.
    owner : object, optional
        Retain this owner of the captured parameters instead of the callable.
    """

    @staticmethod
    def input_device(inputs):
        """Return the common CUDA device of the flat input tensors."""
        if not isinstance(inputs, (tuple, list)) or not inputs:
            raise ValueError("Replay requires a nonempty tuple of CUDA tensors.")
        if not all(
            isinstance(x, torch.Tensor) and x.is_cuda and x.layout == torch.strided
            for x in inputs
        ):
            raise ValueError("Replay requires strided CUDA tensor inputs.")
        device = inputs[0].device
        if any(x.device != device for x in inputs):
            raise ValueError("Replay inputs must all be on the same CUDA device.")
        return device

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, runner, inputs, *, context=None, owner=None):
        from equivariantx.ops.common.cuda.graph import retain_constants

        self.owner = runner if owner is None else owner
        self.device = self.input_device(inputs)
        self.context = ReplayContext(self.device) if context is None else context
        if self.context.device != self.device:
            raise ValueError("Replay context and input devices differ.")
        self.context.check()
        self.inputs = tuple(x.clone() for x in inputs)
        if any(a.stride() != b.stride() for a, b in zip(self.inputs, inputs)):
            raise ValueError("Replay requires dense, non-overlapping input layouts.")
        self.constants = {}
        with torch.cuda.device(self.device), retain_constants(self.constants):
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(self.context.stream)
            with torch.cuda.stream(side):
                runner(*self.inputs)
            side.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.graph, stream=side, capture_error_mode="thread_local"
            ):
                self.outputs = runner(*self.inputs)
        self.output_tree = None
        if isinstance(self.outputs, torch.Tensor):
            leaves = (self.outputs,)
        elif type(self.outputs) in (tuple, list) and all(
            isinstance(x, torch.Tensor) for x in self.outputs
        ):
            leaves = self.outputs
        else:
            from torch.utils._pytree import tree_flatten

            self.outputs, self.output_tree = tree_flatten(self.outputs)
            leaves = self.outputs
        if not all(
            x is None or (isinstance(x, torch.Tensor) and x.device == self.device)
            for x in leaves
        ):
            raise ValueError("Replay output leaves must be CUDA tensors or None.")

    @torch.no_grad()
    def __call__(self, *inputs):
        self.context.check()
        if len(inputs) != len(self.inputs) or any(
            not isinstance(x, torch.Tensor)
            or x.layout != torch.strided
            or x.device != buf.device
            or x.dtype != buf.dtype
            or x.shape != buf.shape
            or x.stride() != buf.stride()
            for buf, x in zip(self.inputs, inputs)
        ):
            raise ValueError("Replay input shape, stride, dtype or device changed.")
        with torch.cuda.device(self.device):
            for buf, value in zip(self.inputs, inputs):
                buf.copy_(value)
        return self._replay()

    @torch.no_grad()
    def replay_staged(self):
        """Execute the program on its current input buffers and return owned outputs."""
        self.context.check()
        return self._replay()

    def _replay(self):
        with torch.cuda.device(self.device):
            self.graph.replay()
            if self.output_tree is not None:
                from torch.utils._pytree import tree_unflatten

                return tree_unflatten(
                    [None if x is None else x.clone() for x in self.outputs],
                    self.output_tree,
                )
            if isinstance(self.outputs, torch.Tensor):
                return self.outputs.clone()
            return type(self.outputs)(x.clone() for x in self.outputs)
