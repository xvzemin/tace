################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Replay the complete compiled loss and gradient program.

Parameters and optimizer matrices retain their original addresses. Input
buffers belong to each shape bucket; temporary allocations share one graph
pool. The optimizer and all training state updates remain outside capture.
"""

import gc
import logging
from collections import OrderedDict
from contextlib import contextmanager, nullcontext

import torch


@contextmanager
def capture_lifetime():
    """Keep cyclic GC from unloading compiled CUDA modules during capture."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class CapturedTraining:
    """Capture and replay explicit joint training programs.

    Parameters
    ----------
    adapter : torch.nn.Module
        Graph and property adapter.
    loss_fn : torch.nn.Module
        Tensor loss.
    workspace : GradientWorkspace
        Parameter gradient storage.
    maximum : int
        Maximum number of captured graphs and pending signatures, each.
    shared_graph_plan : bool
        Reuse graph plans within each joint invocation.
    defer_new_shapes : bool
        Capture the first signature immediately and new signatures on a repeat.
    measure : bool
        Compare direct joint steps and graph replay on recurring workloads.
    """

    def __init__(
        self,
        adapter,
        loss_fn,
        workspace,
        maximum=256,
        shared_graph_plan=True,
        *,
        defer_new_shapes: bool = False,
        measure: bool = False,
    ):
        self.plan_scope = nullcontext
        if shared_graph_plan:
            from ..fusion.cgtp.graph import graph_plan_scope

            self.plan_scope = graph_plan_scope
        self.adapter = adapter
        self.loss_fn = loss_fn
        self.workspace = workspace
        self.memory_pool = torch.cuda.MemPool()
        self.pool = self.memory_pool.id
        self.stream = torch.cuda.Stream()
        self.entries = OrderedDict()
        self.maximum = maximum
        self.pending = OrderedDict() if defer_new_shapes else None
        self.trials = OrderedDict() if measure else None
        self.direct_steps = 0
        self.warmups = 0
        self.pool_resets = 0
        self.captures = 0
        self.programs = {}
        self.constants = {}
        if maximum < 1:
            raise ValueError("The graph cache must hold at least one entry")

    def release_pool(self):
        """Release captured workspaces while retaining compiled programs and state."""
        torch.cuda.synchronize(self.stream.device)
        self.entries.clear()
        if self.pending is not None:
            self.pending.clear()
        self.constants.clear()
        self.memory_pool = torch.cuda.MemPool()
        self.pool = self.memory_pool.id
        gc.collect()
        torch.cuda.empty_cache()
        self.pool_resets += 1

    def run_batch(self, data, cutoff, *, accumulate=False):
        """Execute one optimizer batch with a shared loss denominator across chunks."""
        from ..compile.joint import prepare_joint_labels
        from ..memory import batches, concatenate, workspace
        from .padding import pad_batch

        parts = (data,)
        if "source_idx" in data and data["ptr"].numel() > 2:
            plan, budget = workspace(self.adapter, data)
            if budget:
                data = prepare_joint_labels(self.loss_fn, data)
                parts = batches(data, plan, budget, labels=True)
        outputs, total = [], None
        for part in parts:
            nodes = part["positions"].shape[0]
            predictions, value = self(
                pad_batch(part, 64, 1024, cutoff=cutoff),
                accumulate=accumulate or bool(outputs),
            )
            outputs.append(
                {
                    key: tensor[:nodes] if key in ("forces", "node_energy") else tensor
                    for key, tensor in predictions.items()
                }
            )
            total = value if total is None else total + value
        return concatenate(outputs), total.detach()

    def __call__(self, batch, *, accumulate=False):
        from torch._inductor import config

        from equivariantx.ops.common.cuda.graph import retain_constants
        from tace.execution.compile.joint import (
            JointTraining,
            graph_count_key,
            prepare_joint_labels,
        )

        from ..fusion.cgtp.extensions import extension_identity
        from ..fusion.cgtp.precision import validate_call
        from ..fusion.cgtp.program import MixedGradientPass

        validate_call(batch)
        extension_identity()
        # The distributed loss counts must be prepared exactly once per step,
        # including ranks whose graph signature is already cached.
        batch = prepare_joint_labels(
            self.loss_fn, self.adapter.prepare_property_data(batch)
        )
        signature = tuple(
            (key, tuple(value.shape), value.dtype, tuple(value.stride()))
            if torch.is_tensor(value)
            else (key, repr(value))
            for key, value in sorted(batch.items())
        )
        # Replay writes a complete gradient. Additional chunks must add to it.
        first_use = accumulate or signature not in self.entries
        trial = end = None
        # Large, load-balanced batches vary along all three axes. Reuse the
        # dynamic CUDA program without pinning a second workspace per shape.
        dynamic = accumulate or (
            self.trials is not None
            and graph_count_key(batch) is None
            and batch["edge_index"].shape[1] >= 65536
        )
        direct = dynamic
        if self.trials is not None and not dynamic:
            from ..replay import ReplayTrial

            key = (
                batch["positions"].device,
                (batch["positions"].shape[0] - 1).bit_length(),
                (batch["edge_index"].shape[1] - 1).bit_length(),
                batch["ptr"].numel(),
            )
            if key not in self.trials:
                if len(self.trials) == self.maximum:
                    self.trials.popitem(last=False)
                self.trials[key] = ReplayTrial(
                    model=self.adapter,
                    signature=(key[1:], tuple(sorted(batch))),
                    source=__file__,
                )
            self.trials.move_to_end(key)
            trial = self.trials[key]
            direct = not trial.prefer_alternate()
            if direct:
                self.entries.pop(signature, None)
                first_use = True
                end = trial.start(False)
            elif not first_use:
                end = trial.start(True)
        if first_use:
            # Compile with the replay buffers: reduced counts may be unaligned views.
            static = {
                key: value.clone()
                if torch.is_tensor(value) and (not dynamic or value.storage_offset())
                else value
                for key, value in batch.items()
            }
            contract = (
                graph_count_key(batch),
                tuple(sorted(batch)),
                min(batch["positions"].shape[0], 2),
                min(batch["edge_index"].shape[1], 2),
            )
            if contract not in self.programs:
                if self.programs:
                    # A final partial batch has a different static graph count.
                    # Autotuning needs device memory before execution can retry.
                    self.release_pool()
                    logging.info(
                        "Released CUDA Graph workspaces before compiling a new training contract"
                    )
                with config.patch(MixedGradientPass.for_training(self.adapter)):
                    self.programs[contract] = JointTraining(
                        self.adapter, self.loss_fn, static
                    )
            program = self.programs[contract]
            if dynamic:
                with self.plan_scope():
                    predictions, loss = program(static)
                    self.workspace.attach_loss(loss, accumulate=accumulate)
                self.direct_steps += 1
                return predictions, loss.detach()
            device = batch["positions"].device
            current = torch.cuda.current_stream(device)
            self.stream.wait_stream(current)
            for attempt in range(2):
                try:
                    # Warmup and capture share a pool, but older graphs pin its
                    # address ranges. A larger shape can need a fresh pool.
                    with (
                        capture_lifetime(),
                        torch.cuda.stream(self.stream),
                        torch.cuda.use_mem_pool(self.memory_pool, device),
                        self.plan_scope(),
                        retain_constants(self.constants),
                    ):
                        predictions, loss = program(static)
                        self.workspace.attach_loss(loss)
                    break
                except torch.OutOfMemoryError:
                    if attempt or not self.entries:
                        raise
                # Leave the exception handler first so its traceback releases
                # temporary tensors. Parameters and optimizer state stay live.
                self.release_pool()
                logging.info(
                    "Released cached CUDA Graphs for a larger training workspace"
                )
            self.stream.synchronize()
            self.warmups += 1
            outputs = {
                key: value.detach().clone() for key, value in predictions.items()
            }
            loss_buffer = loss.detach().clone()
            del predictions, loss
            if direct:
                if end is not None:
                    end.record()
                self.direct_steps += 1
                return outputs, loss_buffer
            if (
                self.pending is not None
                and self.entries
                and signature not in self.pending
            ):
                self.pending[signature] = None
                if len(self.pending) > self.maximum:
                    self.pending.popitem(last=False)
                self.direct_steps += 1
                return outputs, loss_buffer
            graph = torch.cuda.CUDAGraph()
            # DataLoader pin-memory threads allocate independently of this graph.
            with (
                capture_lifetime(),
                torch.cuda.graph(
                    graph,
                    stream=self.stream,
                    pool=self.memory_pool,
                    capture_error_mode="thread_local",
                ),
                self.plan_scope(),
                retain_constants(self.constants),
            ):
                predictions, loss = program(static)
                self.workspace.attach_loss(loss)
                mask = tuple(
                    parameter.grad is not None
                    for parameter in self.workspace.parameters
                )
                torch._foreach_copy_(
                    list(outputs.values()), [predictions[key] for key in outputs]
                )
                loss_buffer.copy_(loss.detach())
            del predictions, loss
            self.entries[signature] = (static, graph, (outputs, loss_buffer), mask)
            if self.pending is not None:
                self.pending.pop(signature, None)
            self.captures += 1
            while len(self.entries) > self.maximum:
                self.entries.popitem(last=False)
        static, graph, result, mask = self.entries[signature]
        self.entries.move_to_end(signature)
        # Warmup already evaluated the current inputs and filled the workspace.
        if not first_use:
            for key, value in batch.items():
                if torch.is_tensor(value):
                    static[key].copy_(value)
            graph.replay()
            if end is not None:
                end.record()
        for parameter, view, active in zip(
            self.workspace.parameters, self.workspace.views, mask
        ):
            parameter.grad = view if active else None
        return result
