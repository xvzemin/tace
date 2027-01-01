################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, Sequence, Union

import torch

from tace.dataset.quantity import STATE_FIELDS
from tace.models.adapter import TensorModel
from tace.models.hessian import (
    compiled_hessian,
    finite_difference_products,
    hessian_products,
    hessian_subgraph,
    mixed_hessian,
    packed_hessian,
)
from tace.models.lammps import AOTI_LAMMPS_GHOST_EXCHANGE, Graph
from tace.models.utils import (
    compute_symmetric_displacement,
    graph_displacements,
    stress_from_virials,
)

from .compile import compiled_call, model_state_values, trace_and_compile


class GraphTensorModel(TensorModel):
    """Tensor ABI shared by graph export and live compilation."""

    shape_padding = True

    def _input_keys(self, data: Dict[str, torch.Tensor]) -> tuple[str, ...]:
        required = [
            "positions",
            "node_type",
            "edge_index",
            "edge_shifts",
            "lattice",
            "batch",
            "ptr",
            *STATE_FIELDS,
        ]
        if "fidelity_idx" in data:
            required.append("fidelity_idx")
        if "hvp_direction" in data:
            required.append("hvp_direction")
        if "pbc" in data:
            required.append("pbc")
        if "edge_pair_rows" in data:
            required.extend(("edge_pair_rows", "edge_pair_inverse"))
        if self._requires_noncollinear_magmoms():
            required.append("initial_noncollinear_magmoms")
        if "direct_hessian" in self.get_target_property():
            required.extend(
                [
                    "direct_hessian_pair_index",
                    "direct_hessian_edge_pairs",
                    "direct_hessian_edge_shifts",
                ]
            )
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"missing compile inputs: {missing}")
        return tuple(required)

    def _output_keys(self) -> tuple[str, ...]:
        target_property = self.get_target_property()
        keys = []
        if "energy" in target_property:
            keys.extend(["energy", "node_energy"])
        keys.extend(
            key
            for key in (
                "direct_forces",
                "direct_virials",
                "direct_stress",
                "forces",
                "virials",
                "stress",
                "noncollinear_magnetic_forces",
                "charges",
                "direct_hessian",
            )
            if key in target_property
        )
        return tuple(keys)

    def _requires_noncollinear_magmoms(self) -> bool:
        return (
            "initial_noncollinear_magmoms" in self.get_embedding_property()
            or "noncollinear_magnetic_forces" in self.get_target_property()
        )


class CompileTensorModel(GraphTensorModel):
    allowed_properties = frozenset(
        {
            "energy",
            "forces",
            "stress",
            "virials",
            "direct_forces",
            "direct_stress",
            "direct_virials",
            "noncollinear_magnetic_forces",
            "charges",
            "direct_hessian",
            "hessian",
        }
    )

    def __init__(self, readout_fn: torch.nn.Module) -> None:
        self._validate_target_property(readout_fn.target_property)
        object.__setattr__(self, "_compiled_cache", {})
        super().__init__(readout_fn)

    def forward(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, Union[torch.Tensor, None]]:
        if self.flags.compute_hessian:
            return self._curvature_forward(data)
        if self._should_compile(data):
            from ..memory import compact_forward, workspace

            plan, budget = workspace(self, data)
            if budget:
                return compact_forward(self, data, plan, budget)
            return self._compiled_forward(data)
        return super().forward(data)

    def _curvature_forward(self, data, *, curvature=True):
        if not self._should_compile(data):
            return self._evaluate(data, curvature=curvature)
        if not curvature:
            return self._compiled_forward(data)
        if "hessian_graphs" in data and not data["hessian_graphs"].numel():
            result = self._compiled_forward(data)
            probes = data.get("hvp_directions")
            key, width = ("hessian", 3) if probes is None else ("hvp", probes.shape[-1])
            result[key] = result["energy"].reshape(-1)[:0].reshape(0, 3, width)
            return result
        if "hvp_displacement" in data:
            result = self._compiled_forward(data)
            geometry = (
                hessian_subgraph(self, data) if "hessian_graphs" in data else data
            )
            result["hvp"] = finite_difference_products(
                self,
                geometry,
                data["hvp_directions"],
                data["hvp_displacement"],
                lambda batch: self._compiled_forward(batch)["forces"],
            )
            return result
        if "hessian_graphs" in data:
            if not set(self.get_target_property()) <= {
                "energy",
                "forces",
                "stress",
                "virials",
                "hessian",
            }:
                return self._evaluate(data)
            return mixed_hessian(self, data, self._curvature_forward)
        if not self.training and "hvp_directions" not in data:
            # Trace the explicit force graph once. Its backward must preserve
            # saved intermediates for all 3N directions, not donate them.
            from torch._functorch import config

            with torch.enable_grad(), config.patch(donated_buffer=False):
                data = self.prepare_property_data(data)
                positions = data["positions"].requires_grad_(True)
                result = self._compiled_forward(data, differentiate_forces=True)
                result["hessian"] = packed_hessian(
                    result["forces"],
                    positions,
                    data["ptr"],
                    consume=data.get("_hessian_consumer"),
                )
            return result
        return compiled_hessian(data, self._compiled_forward)

    def forward_loss(self, data, loss_fn):
        """Return predictions and a loss connected to the trainable parameters.

        Parameters
        ----------
        data : dict
            Batched graph inputs and labels.
        loss_fn : WeightedSumLoss or UncertaintyLoss
            Training loss, including property weights.
        """
        from .joint import joint_training

        if self.flags.compute_hessian:
            if getattr(loss_fn, "hvp_displacement", None) is not None:
                data = dict(data, hvp_displacement=loss_fn.hvp_displacement)
            output = self(data)
            return output, loss_fn(output, data)
        data = self.prepare_property_data(data)
        if self.training:
            from ..memory import compact_forward, workspace

            plan, budget = workspace(self, data)
            if budget:
                output = compact_forward(self, data, plan, budget)
                return output, loss_fn(output, data)
            return joint_training(self, loss_fn, data)
        output = self(data)
        return output, loss_fn(output, data)

    def reset_target_property(self, target_property: list[str]) -> None:
        self._validate_target_property(target_property)
        self._compiled_cache.clear()
        super().reset_target_property(target_property)

    def reset_fidelity_idx(self, fidelity_idx: Union[int, None] = 0) -> None:
        if hasattr(self, "_compiled_cache"):
            self._compiled_cache.clear()
        super().reset_fidelity_idx(fidelity_idx)

    def _apply(self, fn, recurse: bool = True):
        self._compiled_cache.clear()
        return super()._apply(fn, recurse)

    def __getstate__(self):
        state = super().__getstate__()
        state["_compiled_cache"] = {}
        return state

    def _should_compile(self, data: Dict[str, torch.Tensor]) -> bool:
        if self.lmp:
            return False
        valid_graph = data["positions"].shape[0] > 1 and data["edge_index"].shape[1] > 1
        if not valid_graph:
            return False
        return (
            self.flags.compute_hessian or not self.training or data["ptr"].shape[0] > 2
        )

    def _compiled_forward(
        self, data: Dict[str, torch.Tensor], *, differentiate_forces=False
    ) -> Dict[str, Union[torch.Tensor, None]]:
        data = self.prepare_property_data(data)
        input_keys = self._input_keys(data)
        output_keys = self._output_keys()
        if "hvp_direction" in input_keys:
            output_keys += ("hvp",)
        # A singleton FX trace can bake a [1, 3, 3] expansion into cell gradients.
        single = data["ptr"].numel() == 2
        cache_key = (
            self.training,
            input_keys,
            output_keys,
            single,
            differentiate_forces,
        )
        cache = self._compiled_cache
        if cache_key not in cache:
            flat_model = FlatTorchModel(self, input_keys, output_keys)
            if differentiate_forces:
                flat_model.training_mode = True
            inputs = tuple(data[key] for key in input_keys)
            cache[cache_key] = (
                flat_model,
                *trace_and_compile(
                    flat_model,
                    inputs,
                    backend=getattr(self.readout_fn, "compile_backend", "inductor"),
                    shape_padding=self.shape_padding,
                ),
            )

        flat_model, compiled, parameter_names, buffer_names = cache[cache_key]
        if differentiate_forces:
            state = model_state_values(flat_model, parameter_names, buffer_names)
            outputs = compiled(
                *(data[key] for key in input_keys), *(value.detach() for value in state)
            )
        elif self.training:
            outputs = compiled_call(
                compiled,
                flat_model,
                (data[key] for key in input_keys),
                parameter_names,
                buffer_names,
            )
        else:
            # The traced evaluation graph already contains the explicit
            # first-derivative operations used to compute forces, stress, and
            # magnetic forces.  Do not ask AOTAutograd to build another graph
            # around those outputs when evaluation never differentiates them.
            with torch.no_grad():
                # Keep batch, atom and edge counts independent of model dimensions.
                # Mark views so the caller's graph tensors stay untouched.
                for key in input_keys:
                    axis = int(key in {"edge_index", "direct_hessian_pair_index"})
                    if data[key].size(axis) > 1:
                        data[key] = data[key].view_as(data[key])
                        torch._dynamo.maybe_mark_dynamic(data[key], axis)
                outputs = compiled_call(
                    compiled,
                    flat_model,
                    (data[key] for key in input_keys),
                    parameter_names,
                    buffer_names,
                )
        result: Dict[str, Union[torch.Tensor, None]] = {
            "energy": None,
            "node_energy": None,
            "forces": None,
            "virials": None,
            "stress": None,
            "direct_forces": None,
            "direct_virials": None,
            "direct_stress": None,
            "noncollinear_magnetic_forces": None,
            "charges": None,
            "direct_hessian": None,
        }
        result.update(zip(output_keys, outputs))
        if self.flags.compute_hessian:
            result["hessian"] = None
        return result

    @classmethod
    def _validate_target_property(cls, target_property: list[str]) -> None:
        invalid = set(target_property) - cls.allowed_properties
        if invalid:
            raise ValueError(
                "Compiled execution only supports energy, direct_forces, "
                "direct_stress, direct_virials, forces, stress, virials and "
                "noncollinear_magnetic_forces, charges, hessian and direct_hessian; "
                f"got {sorted(invalid)}"
            )
        if {
            "forces",
            "stress",
            "virials",
            "noncollinear_magnetic_forces",
        } & set(target_property):
            if "energy" not in target_property:
                raise ValueError(
                    "Compiled execution requires energy for forces, stress, virials, "
                    "and noncollinear magnetic forces."
                )


def as_compile_tensor_model(model: torch.nn.Module) -> CompileTensorModel:
    if isinstance(model, CompileTensorModel):
        return model
    if hasattr(model, "readout_fn"):
        wrapped = CompileTensorModel(model.readout_fn)
        wrapped.reset_fidelity_idx(model.get_fidelity_idx())
        if hasattr(model, "finetune_config"):
            wrapped.finetune_config = model.finetune_config
            wrapped.finetune_frozen = model.finetune_frozen
        # The readout is the caller's live module. Keep its individual
        # training/eval modes (e.g. frozen statistics during fine-tuning).
        wrapped.training = model.training
        return wrapped
    raise TypeError("Graph compilation requires a TensorModel-like model.")


class FlatTorchModel(torch.nn.Module):
    def __init__(
        self,
        model: GraphTensorModel,
        input_keys: Sequence[str],
        output_keys: Sequence[str],
    ) -> None:
        super().__init__()
        self.readout_fn = model.readout_fn
        self.input_keys = tuple(input_keys)
        self.output_keys = tuple(output_keys)
        self.fidelity_idx = model.fidelity_idx
        self.compute_forces = model.flags.compute_forces
        self.compute_stress = model.flags.compute_stress
        self.compute_virials = model.flags.compute_virials
        self.compute_noncollinear_magnetic_forces = (
            model.flags.compute_noncollinear_magnetic_forces
        )
        self.training_mode = model.training

    def forward(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        data = {key: value for key, value in zip(self.input_keys, args)}
        graph = self._prepare_graph(data)
        output = self.readout_fn(data, graph)
        if (
            self.compute_forces
            or self.compute_stress
            or self.compute_virials
            or self.compute_noncollinear_magnetic_forces
        ):
            output.update(self._first_derivatives(data, graph, output["energy"]))
        if "hvp_direction" in data:
            output["hvp"] = hessian_products(
                output["forces"],
                graph.positions,
                data["hvp_direction"].unsqueeze(0),
                create_graph=self.training_mode,
            )[0]
        return tuple(output[key] for key in self.output_keys)

    def _prepare_graph(
        self, data: Dict[str, torch.Tensor], *, edge_derivatives=False
    ) -> Graph:
        node_fidelity = (
            data["fidelity_idx"][data["batch"]]
            if "fidelity_idx" in data
            else torch.full_like(data["batch"], self.fidelity_idx, dtype=torch.int64)
        )
        num_graphs = data["ptr"].numel() - 1
        if not edge_derivatives:
            data["positions"].requires_grad_(self.compute_forces)
        if self.compute_noncollinear_magnetic_forces:
            data["initial_noncollinear_magmoms"].requires_grad_(True)
        displacement = (
            compute_symmetric_displacement(data, num_graphs)
            if not edge_derivatives and (self.compute_stress or self.compute_virials)
            else None
        )
        edge_vector = graph_displacements(data)
        if edge_derivatives:
            edge_vector = edge_vector.detach().requires_grad_(True)
        edge_length = torch.linalg.vector_norm(edge_vector, dim=-1, keepdim=True)
        num_atoms_arange = torch.arange(
            data["positions"].shape[0],
            device=data["positions"].device,
            dtype=torch.int64,
        )
        return Graph(
            lmp=False,
            lmp_data=None,
            lmp_natoms=(data["positions"].size(0), 0),
            num_graphs=num_graphs,
            displacement=displacement,
            positions=data["positions"],
            edge_vector=edge_vector,
            edge_length=edge_length,
            lattice=data["lattice"],
            node_fidelity=node_fidelity,
            num_atoms_arange=num_atoms_arange,
            node_type=data["node_type"],
            edge_derivatives=edge_derivatives,
        )

    def _first_derivatives(
        self,
        data: Dict[str, torch.Tensor],
        graph: Graph,
        energy: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        inputs = []
        if self.compute_forces:
            inputs.append(graph.positions)
        if self.compute_stress or self.compute_virials:
            inputs.append(graph.displacement)
        if self.compute_noncollinear_magnetic_forces:
            inputs.append(data["initial_noncollinear_magmoms"])
        if not inputs:
            return {}

        grads = torch.autograd.grad(
            outputs=energy,
            inputs=inputs,
            grad_outputs=torch.ones_like(energy),
            retain_graph=self.training_mode or "hvp_direction" in data,
            create_graph=self.training_mode or "hvp_direction" in data,
            allow_unused=True,
        )

        output: Dict[str, torch.Tensor] = {}
        grad_index = 0
        if self.compute_forces:
            grad = grads[grad_index]
            output["forces"] = (
                torch.zeros_like(graph.positions) if grad is None else -grad
            )
            grad_index += 1
        if self.compute_stress or self.compute_virials:
            grad = grads[grad_index]
            virials = torch.zeros_like(data["lattice"]) if grad is None else -grad
            output["virials"] = virials
            if self.compute_stress:
                output["stress"] = stress_from_virials(
                    virials, data["lattice"], data.get("pbc")
                )
            grad_index += 1
        if self.compute_noncollinear_magnetic_forces:
            grad = grads[grad_index]
            magmoms = data["initial_noncollinear_magmoms"]
            output["noncollinear_magnetic_forces"] = (
                torch.zeros_like(magmoms) if grad is None else -grad
            )
        return output


class FlatLammpsModel(torch.nn.Module):
    def __init__(
        self,
        model: CompileTensorModel,
        input_keys: Sequence[str],
        *,
        local_owners: bool = False,
    ) -> None:
        super().__init__()
        if "energy" not in model.get_target_property():
            raise ValueError("LAMMPS AOTI export requires an energy model.")
        self.readout_fn = model.readout_fn
        self.input_keys = tuple(input_keys)
        self.fidelity_idx = model.fidelity_idx
        self.local_owners = local_owners

    def forward(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        data = {key: value for key, value in zip(self.input_keys, args)}
        graph = self._prepare_graph(data)
        output = self.readout_fn(data, graph)
        pair_forces = torch.autograd.grad(
            outputs=output["energy"],
            inputs=graph.edge_vector,
            grad_outputs=torch.ones_like(output["energy"]),
            retain_graph=False,
            create_graph=False,
        )[0]
        if pair_forces is None:
            pair_forces = torch.zeros_like(graph.edge_vector)
        return output["energy"][0], output["node_energy"], pair_forces

    def _prepare_graph(self, data: Dict[str, torch.Tensor]) -> Graph:
        node_fidelity = (
            data["fidelity_idx"][data["batch"]]
            if "fidelity_idx" in data
            else torch.full_like(data["batch"], self.fidelity_idx, dtype=torch.int64)
        )
        nlocal = data["batch"].size(0)
        nghosts = data["node_type"].size(0) - nlocal
        dtype = data["edge_vector"].dtype
        device = data["node_type"].device
        positions = torch.zeros((nlocal, 3), dtype=dtype, device=device)
        edge_vector = data["edge_vector"].requires_grad_(True)
        edge_length = torch.linalg.vector_norm(edge_vector, dim=-1, keepdim=True)
        return Graph(
            lmp=True,
            lmp_data=None if self.local_owners else AOTI_LAMMPS_GHOST_EXCHANGE,
            lmp_natoms=(nlocal, nghosts),
            num_graphs=2,
            displacement=None,
            positions=positions,
            edge_vector=edge_vector,
            edge_length=edge_length,
            lattice=torch.zeros((2, 3, 3), dtype=dtype, device=device),
            node_fidelity=node_fidelity,
            num_atoms_arange=torch.arange(nlocal, device=device, dtype=torch.int64),
            node_type=data["node_type"],
        )
