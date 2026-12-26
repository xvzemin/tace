################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Whole-model CUDA replay for molecular energy and force training."""

import logging

import torch

from equivariantx.ops.common.cuda.graph import retain_constants
from tace.models.adapter import TensorModel
from tace.training.loss import NormalLoss
from tace.training.loss.common import prepare_tensor_loss_counts

from ..training.buckets import _LocalParameterVJP
from ..training.capture import capture_lifetime
from ..training.replay_loss import _bind_parameter_loss, _Bindings, _loss_signature
from .common import shared_parameter_copy
from .matching import spherical_release_representation

TASKS = {"training"}


def matches(model, *, task):
    """Check for a single-head molecular CGTP model with shared multipoles."""
    rep = spherical_release_representation(model)
    if type(model) is not TensorModel or rep is None or task not in TASKS:
        return False
    cfg = model.readout_fn.model_config
    llr = getattr(model.readout_fn, "llr", None)
    return (
        llr is not None
        and not llr.extra_neighbors
        and llr.cluster.conv.backend == llr.propagate.conv.backend == "cuda"
        and model.get_model_dtype() == torch.float32
        and model.num_fidelities == 1
        and set(model.get_target_property()) == {"energy", "forces"}
        and set(model.get_embedding_property()) <= {"total_charge", "total_spin"}
        and cfg["atomic_basis"]["type"] == "cgtp"
        and cfg["product_basis"]["type"] == "nl_cgtp"
        and not cfg["sigma_reparam"]
        and not model.uses_reciprocal_weights()
    )


def optimize(model):
    """Keep the native modules, optimizer leaves and checkpoint keys."""
    result = shared_parameter_copy(model)
    result.__class__ = MultipoleTrainingModel
    return result


def sizes(data):
    return (
        data["ptr"].numel() - 1,
        data["positions"].size(0),
        data["edge_index"].size(1),
        data["llr_pair_i"].numel(),
    )


def capacity(shape):
    # Reserve one separate dummy molecule and at least one atom per spare
    # graph. No padding atom may enter a real charge/spin normalization.
    g, n, e, p = shape
    return g + 2, n + max(32, n // 20), e + e // 20, p + p // 10


@torch.no_grad()
def pack(data, limits):
    """Pad short edges and all-pairs edges strictly inside a zero-weight molecule."""
    g, n, e, p = sizes(data)
    graphs, nodes, edges, pairs = limits
    extra = nodes - n - (graphs - g - 1)
    device = data["positions"].device
    ptr = torch.arange(nodes - graphs + g + 1, nodes + 1, device=device)
    result = {
        key: value.clone()
        for key, value in data.items()
        if key.startswith(("_loss_", "_valid_"))
        or key in ("llr_nodes", "llr_owner", "llr_modes")
    }
    result["ptr"] = torch.cat((data["ptr"], ptr))
    result["batch"] = torch.cat(
        (
            data["batch"],
            torch.arange(nodes - n, device=device).sub(extra - 1).clamp_min_(0) + g,
        )
    )
    for key in ("node_type", "atomic_numbers", "positions", "forces", "num_neighbors"):
        if key in data:
            x = data[key]
            tail = x.new_zeros((nodes - n, *x.shape[1:]))
            if key in ("node_type", "atomic_numbers"):
                tail[:] = x[-1]
            elif key == "positions":
                tail[1::2, 0] = 1.0
            result[key] = torch.cat((x, tail))
    for key in (
        "energy",
        "energy_weight",
        "forces_weight",
        "entropy",
        "lattice",
        "pbc",
        "total_charge",
        "total_spin",
        "source_idx",
        "fidelity_idx",
    ):
        if key in data:
            x = data[key]
            result[key] = torch.cat((x, x.new_zeros((graphs - g, *x.shape[1:]))))
    dummy = torch.arange(edges - e, device=device) % (extra // 2 * 2)
    result["edge_index"] = torch.cat(
        (data["edge_index"], torch.stack((dummy, dummy ^ 1)) + n), dim=1
    )
    shifts = data["edge_shifts"]
    result["edge_shifts"] = torch.cat((shifts, shifts.new_zeros((edges - e, 3))))
    dummy = torch.arange(pairs - p, device=device) % (extra // 2 * 2)
    result["llr_pair_i"] = torch.cat((data["llr_pair_i"], dummy + n))
    result["llr_pair_j"] = torch.cat((data["llr_pair_j"], (dummy ^ 1) + n))
    return result


class MolecularStep:
    """Record the local E/F loss and parameter VJP, never a DDP collective."""

    def __init__(self, model, signature, data):
        self.signature = signature
        self.limits = capacity(sizes(data))
        self.inputs = pack(data, self.limits)
        self.constants = {}
        self.params = tuple(p for p in model.parameters() if p.requires_grad)
        self.stream = torch.cuda.Stream(device=data["positions"].device)
        self.graph = None

    def fits(self, data):
        g, n, e, p = sizes(data)
        graphs, nodes, edges, pairs = self.limits
        return (
            g < graphs
            and n + graphs - g < nodes
            and e <= edges
            and p <= pairs
            and 2 * n + 32 >= nodes
            and 2 * p >= pairs
        )

    def evaluate(self, model, objective):
        local = _LocalParameterVJP(model, self.params)
        out, loss, grads = local(self.inputs, objective)
        return out["energy"].detach(), out["forces"].detach(), loss.detach(), grads

    def run(self, model, objective, data, warmup):
        g, n, _, _ = sizes(data)
        if not warmup:
            packed = pack(data, self.limits)
            with torch.no_grad():
                for k, dst in self.inputs.items():
                    if torch.is_tensor(dst):
                        dst.copy_(packed[k])
        if warmup:
            current = torch.cuda.current_stream(self.stream.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream), retain_constants(self.constants):
                values = self.evaluate(model, objective)
            current.wait_stream(self.stream)
        else:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                with (
                    capture_lifetime(),
                    retain_constants(self.constants),
                    torch.cuda.graph(
                        self.graph,
                        stream=self.stream,
                        capture_error_mode="thread_local",
                    ),
                ):
                    self.values = self.evaluate(model, objective)
                logging.info(
                    "CUDA Graph: molecular E/F, loss and parameter gradients; capacity G/N/E/P=%s",
                    self.limits,
                )
            self.graph.replay()
            values = self.values
        energy, forces, loss, grads = values
        out = {"energy": energy[:g].clone(), "forces": forces[:n].clone()}
        return out, _bind_parameter_loss(self.params, grads)(loss)


class MultipoleTrainingModel(TensorModel):
    """Share one bounded replay workspace across molecular batches."""

    step = None

    def _apply(self, fn, recurse=True):
        self.step = None
        return super()._apply(fn, recurse)

    def forward_loss(self, batch, objective):
        data = self.prepare_property_data(batch)
        if not (
            self.training
            and type(objective) is NormalLoss
            and tuple(objective.loss_function_name)
            == ("mae_energy_per_atom", "l2mae_forces")
            and not any(objective.loss_function_kwargs)
            and "source_idx" in data
            and data["positions"].is_cuda
            and not torch.is_autocast_enabled("cuda")
        ):
            out = self(data)
            return out, objective(out, data)
        data = prepare_tensor_loss_counts(data, objective.loss_property)
        signature = _loss_signature(objective)
        if self.step is not None and (
            signature != self.step.signature or not self.step.bindings.matches(self)
        ):
            self.step = None
        if data["llr_nodes"].numel() or not data["llr_pair_i"].numel():
            out = self(data)
            return out, objective(out, data)
        if self.step is not None and not self.step.fits(data):
            # A short final batch should not replace the next epoch's workspace.
            if all(size <= limit for size, limit in zip(sizes(data), self.step.limits)):
                out = self(data)
                return out, objective(out, data)
            self.step = None
        warmup = self.step is None
        if warmup:
            self.step = MolecularStep(self, signature, data)
            self.step.bindings = _Bindings(self)
        return self.step.run(self, objective, data, warmup)
