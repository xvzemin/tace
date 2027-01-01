################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import os
from typing import Dict, Union

import torch
from torch import Tensor

from tace.dataset.element import TorchElement
from tace.dataset.quantity import (
    PROPERTIES,
    STATE_FIELDS,
    ComputeFlag,
    representation_inputs,
)
from tace.utils.precision import DATA_DTYPE, apply_model_precision, fixed_matmul

from .hessian import (
    check_finite_difference,
    conservative_hessian,
    mixed_hessian,
    prepare_direct_hessian_inputs,
)
from .lammps import Graph
from .utils import (
    compute_atomic_virials_stresses,
    compute_symmetric_displacement,
    graph_displacements,
    prepare_edge_pairs,
    stress_from_virials,
)


def check_fidelity_elements(mask, data, default, *, training=False):
    """Validate each atom against its structure's head before graph execution."""
    if mask is None or (
        not training and os.getenv("TACE_ALLOW_UNSUPPORTED_ELEMENTS") == "1"
    ):
        return
    ids = data.get("fidelity_idx")
    heads = default if ids is None else ids[data["batch"]]
    torch._assert_async(
        mask[heads, data["node_type"]].all(),
        "The structure contains an element outside the selected fidelity.",
    )


def prepare_graph_state(data):
    """Provide one charge and spin value per structure in graph order."""
    graphs = data["ptr"].numel() - 1
    for key in STATE_FIELDS:
        value = data.get(key)
        if value is None:
            data[key] = data["positions"].new_zeros(graphs, dtype=DATA_DTYPE)
        elif value.numel() != graphs:
            raise ValueError(f"{key} requires one value per structure.")
        else:
            data[key] = value.reshape(-1).to(dtype=DATA_DTYPE)


class TensorModel(torch.nn.Module):
    def __init__(self, readout_fn: torch.nn.Module):
        super().__init__()
        self.readout_fn = readout_fn
        self.model_dtype = getattr(
            readout_fn,
            "model_dtype",
            next((p.dtype for p in readout_fn.parameters()), torch.get_default_dtype()),
        )
        self.num_fidelities = len(getattr(readout_fn, "fidelity", {})) or 1
        self._set_target_property()
        self._set_lammps_mliap()
        self.reset_fidelity_idx()

    def _apply(self, fn, recurse=True):
        return apply_model_precision(self, fn, recurse)

    def forward(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, Union[torch.Tensor, None]]:
        if hasattr(self, "export_tf32") and data["positions"].is_cuda:
            with fixed_matmul(self.export_tf32):
                return self.evaluate_batch(data)
        return self.evaluate_batch(data)

    def evaluate_batch(self, data):
        if (
            not torch.compiler.is_compiling()
            and not torch.jit.is_tracing()
            and not self.lmp
            and data["positions"].is_cuda
        ):
            from tace.execution.memory import compact_forward, workspace

            plan, budget = workspace(self, data)
            if budget:
                return compact_forward(self, data, plan, budget)
        return self._evaluate(data)

    def _evaluate(self, data, *, budget=0, tile=0, curvature=True):
        if (
            "replay_graphs" in data
            and "hvp_displacement" not in data
            and self.flags.compute_hessian
            and not (budget or tile or self.get_embedding_property())
            and set(self.get_target_property())
            <= {"energy", "forces", "stress", "virials", "hessian"}
        ):
            return mixed_hessian(self, data, self._evaluate)
        data = self.prepare_property_data(data)
        if budget:
            data["_bounded"] = True
        # Stress preparation replaces positions and cells with their strained views.
        original = (
            data.copy()
            if "hvp_displacement" in data or "hessian_graphs" in data
            else data
        )
        graph = self.prepare_graph(data)
        if tile:
            from tace.execution.memory import tiled_readout

            RESULTS = tiled_readout(self, data, graph, tile)
        else:
            RESULTS = self.readout_fn(data, graph)
        FIRST = self.first_derivative_fn(data, graph, RESULTS)
        SECOND = (
            self.second_derivative_fn(original, graph, RESULTS, FIRST)
            if curvature
            else {}
        )
        return {**RESULTS, **FIRST, **SECOND}

    def prepare_property_data(
        self, data: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Prepare element indices, FP64 physical inputs, and property-specific data."""
        data = dict(data.items())
        if self.training and "hvp_displacement" in data:
            check_finite_difference(
                self.readout_fn.model_config, data["hvp_displacement"]
            )
        if "node_type" not in data:
            numbers = self.readout_fn.atomic_numbers.to(data["atomic_numbers"].device)
            indices = torch.searchsorted(numbers, data["atomic_numbers"])
            torch._assert_async(
                (
                    (indices < numbers.numel())
                    & (
                        numbers[indices.clamp_max(numbers.numel() - 1)]
                        == data["atomic_numbers"]
                    )
                ).all(),
                "The structure contains an element not supported by this model.",
            )
            data["node_type"] = indices
        else:
            indices = data["node_type"]
            if indices.dtype != torch.int64 or indices.ndim != 1:
                raise TypeError("node_type must be a one-dimensional int64 tensor.")
            torch._assert_async(
                (
                    (indices >= 0) & (indices < self.readout_fn.atomic_numbers.numel())
                ).all(),
                "node_type is outside the model element table.",
            )
        check_fidelity_elements(
            getattr(self.readout_fn, "element_mask", None),
            data,
            self.fidelity_idx,
            training=self.training,
        )
        physical_fields = {"positions", "lattice", "edge_vector"} | set(
            self.get_embedding_property()
        )
        for key in physical_fields:
            value = data.get(key)
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                data[key] = value.to(dtype=DATA_DTYPE)
        if not self.lmp:
            prepare_graph_state(data)
        if self.uses_reciprocal_weights():
            if not torch.compiler.is_compiling():
                prepare_edge_pairs(data)
        else:
            data.pop("edge_pair_rows", None)
            data.pop("edge_pair_inverse", None)
        if "direct_hessian" in self.get_target_property() and not self.lmp:
            data = prepare_direct_hessian_inputs(
                data, self.readout_fn.pair_representation.cutoff
            )
        return data

    def uses_reciprocal_weights(self) -> bool:
        """Whether the radial branch and requested derivatives permit reciprocal edges."""
        rep = getattr(self.readout_fn, "representation", None)
        return (
            not self.lmp
            and getattr(rep, "reciprocal_radial", False)
            and (rep.interactions[0].use_eqx or getattr(rep, "use_luna", False))
            and not (
                self.flags.compute_edge_forces
                or self.flags.compute_atomic_virials
                or self.flags.compute_atomic_stresses
            )
        )

    def first_derivative_fn(
        self, data: Dict[str, Tensor], graph: Graph, results: Dict[str, Tensor]
    ) -> Dict[str, Union[torch.Tensor, None]]:

        E = results["energy"]
        F = None
        V = None
        S = None
        P = None
        C_MAG_F = None
        NC_MAG_F = None
        EDGE_F = None
        A_V = None
        A_S = None

        inputs = []
        if self.flags.compute_forces:
            inputs.append(graph.positions)
        if self.flags.compute_stress or self.flags.compute_virials:
            inputs.append(graph.displacement)
        if self.flags.compute_polarization or self.flags.compute_conservative_dipole:
            inputs.append(data["electric_field"])
        if self.flags.compute_collinear_magnetic_forces:
            inputs.append(data["initial_collinear_magmoms"])
        if self.flags.compute_noncollinear_magnetic_forces:
            inputs.append(data["initial_noncollinear_magmoms"])
        if (
            self.flags.compute_edge_forces
            or self.flags.compute_atomic_virials
            or self.flags.compute_atomic_stresses
        ):
            inputs.append(graph.edge_vector)

        if self.compute_first_derivative:
            grad_outputs = torch.ones_like(E)
            # Unlabeled validation batches need only the force values.
            curvature = (
                "hessian_graphs" not in data or data["hessian_graphs"].numel() > 0
            )
            needs_second_derivatives = (
                curvature
                or self.flags.compute_born_effective_charges
                or self.flags.compute_conservative_polarizability
            )
            grads = torch.autograd.grad(
                outputs=E,
                inputs=inputs,
                grad_outputs=grad_outputs,
                retain_graph=self.training
                or (self.retain_graph and needs_second_derivatives),
                create_graph=self.training
                or (self.create_graph and needs_second_derivatives),
                allow_unused=True,
            )
        idx = 0
        if self.flags.compute_forces:
            grad = grads[idx]
            F = torch.zeros_like(data["positions"]) if grad is None else -grad
            idx += 1
        if self.flags.compute_stress or self.flags.compute_virials:
            grad = grads[idx]
            V = torch.zeros_like(data["lattice"]) if grad is None else -grad
            if self.flags.compute_stress:
                S = stress_from_virials(V, data["lattice"], data.get("pbc"))
            idx += 1
        if self.flags.compute_polarization or self.flags.compute_conservative_dipole:
            grad = grads[idx]
            P = torch.zeros_like(data["electric_field"]) if grad is None else -grad
            idx += 1
        if self.flags.compute_collinear_magnetic_forces:
            grad = grads[idx]
            C_MAG_F = (
                torch.zeros_like(data["initial_collinear_magmoms"])
                if grad is None
                else -grad
            )
            idx += 1
        if self.flags.compute_noncollinear_magnetic_forces:
            grad = grads[idx]
            NC_MAG_F = (
                torch.zeros_like(data["initial_noncollinear_magmoms"])
                if grad is None
                else -grad
            )
            idx += 1
        if (
            self.flags.compute_edge_forces
            or self.flags.compute_atomic_virials
            or self.flags.compute_atomic_stresses
        ):
            grad = grads[idx]
            EDGE_F = (
                torch.zeros_like(graph.edge_vector) if grad is None else grad
            )  # consistency with LAMMPS
            idx += 1
            if not self.lmp:
                A_V, A_S = compute_atomic_virials_stresses(
                    graph.edge_vector,
                    EDGE_F,
                    data["edge_index"],
                    graph.lattice,
                    data["batch"],
                    data["node_type"].size(0),
                    self.flags.compute_atomic_virials,
                    self.flags.compute_atomic_stresses,
                    data.get("pbc"),
                )

        return {
            "forces": F,
            "virials": V,
            "stress": S,
            "polarization": P,
            "conservative_dipole": P,
            "magnetization": None,
            "collinear_magnetic_forces": C_MAG_F,
            "noncollinear_magnetic_forces": NC_MAG_F,
            "edge_forces": EDGE_F,
            "atomic_virials": A_V,
            "atomic_stresses": A_S,
        }

    def second_derivative_fn(
        self,
        data: Dict[str, torch.Tensor],
        graph: Graph,
        extra: Dict[str, torch.Tensor],
        first_derivative: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:

        forces = first_derivative["forces"]
        polarization = first_derivative["polarization"]

        inputs_list: list[torch.Tensor] = []
        if self.flags.compute_born_effective_charges:
            inputs_list.append(graph.positions)
        if self.flags.compute_conservative_polarizability:
            inputs_list.append(data["electric_field"])

        BEC = None
        ALPHA = None
        HESSIAN = None

        BECList = []
        ALPHAList = []
        if (
            self.flags.compute_conservative_polarizability
            or self.flags.compute_born_effective_charges
        ):
            for i in range(3):  # μ = 0,1,2
                polarization_i = polarization.sum(dim=0)[i]  # sum over batch dimension
                grads = torch.autograd.grad(
                    outputs=polarization_i,
                    inputs=inputs_list,
                    retain_graph=(
                        i != 2 or self.training or self.flags.compute_hessian
                    ),
                    create_graph=self.training,
                )
                idx = 0
                if self.flags.compute_born_effective_charges:
                    BEC = grads[idx]
                    idx += 1
                if self.flags.compute_conservative_polarizability:
                    ALPHA = grads[idx]

                if BEC is None:
                    BEC = torch.zeros(
                        graph.positions.shape[0],
                        3,
                        3,
                        device=graph.positions.device,
                        dtype=graph.positions.dtype,
                    )
                if ALPHA is None:
                    ALPHA = torch.zeros_like(data["electric_field"])

                BECList.append(BEC)  # [atoms, 3]
                ALPHAList.append(ALPHA)  # [B,3]

            BEC = torch.stack(BECList, dim=0)  # [3, atoms, 3]
            BEC = BEC.transpose(1, 0)  #        # [atoms, 3 (pol), 3 (pos)]
            ALPHA = torch.stack(ALPHAList, dim=1)  # [B,3,3]

        projected = {}
        if self.flags.compute_hessian:
            response = conservative_hessian(
                self, data, forces, graph.positions, extra["energy"]
            )
            if "hvp_directions" in data:
                projected["hvp"] = response
            else:
                HESSIAN = response

        return {
            **projected,
            "hessian": HESSIAN,
            "conservative_polarizability": ALPHA,
            "born_effective_charges": BEC,
            "magnetic_susceptibility": None,
        }

    def prepare_graph(self, data: Dict[str, torch.Tensor]) -> Graph:

        node_fidelity = (
            data["fidelity_idx"][data["batch"]]
            if ("fidelity_idx" in data)
            else torch.full_like(data["batch"], self.fidelity_idx, dtype=torch.int64)
        )  # used for multi-fidelity and multi-head

        if self.lmp:
            for p in self.get_target_property():
                for requires_grad_p in PROPERTIES[p]["requires_grad_with"]:
                    if p != "forces":
                        data[requires_grad_p].requires_grad_(True)
            dtype = DATA_DTYPE
            device = data["node_type"].device
            nlocal, nghosts = data["natoms"][0], data["natoms"][1]
            num_graphs = 2
            displacement = None
            positions = torch.zeros(
                (int(nlocal), 3),
                dtype=dtype,
                device=device,
            )
            lattice = torch.zeros(
                (num_graphs, 3, 3),
                dtype=dtype,
                device=device,
            )
            edge_vector = data["edge_vector"].requires_grad_(True)
            edge_length = torch.linalg.vector_norm(edge_vector, dim=-1, keepdim=True)
            lmp_data = data["lmp_data"]
            lmp_natoms = (nlocal, nghosts)
            num_atoms_arange = torch.arange(
                nlocal, device=positions.device, dtype=torch.int64
            )
        else:
            requires_grad_p_list = []
            for p in self.get_target_property():
                for requires_grad_p in PROPERTIES[p]["requires_grad_with"]:
                    requires_grad_p_list.append(requires_grad_p)
                    if requires_grad_p != "edge_vector":
                        data[requires_grad_p].requires_grad_(True)
            dtype = DATA_DTYPE
            device = data["positions"].device
            positions = data["positions"]
            num_graphs = data["ptr"].numel() - 1
            if self.flags.compute_virials or self.flags.compute_stress:
                displacement = compute_symmetric_displacement(data, num_graphs)
            else:
                displacement = None
            edge_vector = graph_displacements(data)
            if "edge_vector" in requires_grad_p_list:
                edge_vector.requires_grad_(True)
            edge_length = torch.linalg.vector_norm(edge_vector, dim=-1, keepdim=True)
            lattice = data["lattice"]
            lmp_data = None
            lmp_natoms = (positions.size(0), 0)
            num_atoms_arange = torch.arange(
                positions.shape[0], device=positions.device, dtype=torch.int64
            )

        return Graph(
            lmp=self.lmp,
            lmp_data=lmp_data,
            lmp_natoms=lmp_natoms,
            num_graphs=num_graphs,
            displacement=displacement,
            positions=positions,
            edge_vector=edge_vector,
            edge_length=edge_length,
            lattice=lattice,
            node_fidelity=node_fidelity,
            num_atoms_arange=num_atoms_arange,
            node_type=data["node_type"],
            edge_derivatives=not self.lmp and "edge_vector" in requires_grad_p_list,
        )

    def get_fidelity_idx(self) -> int:
        return int(self.fidelity_idx)

    def reset_fidelity_idx(self, fidelity_idx: Union[int, None] = 0) -> None:
        if fidelity_idx is not None:
            self.fidelity_idx = fidelity_idx

    def get_embedding_property(self) -> list[str]:
        embedding_property = set(self.readout_fn.embedding_property)
        for target in self.get_target_property():
            required = (
                PROPERTIES[target]["must_be_with"]
                + PROPERTIES[target]["requires_grad_with"]
            )
            embedding_property.update(
                p
                for p in required
                if p in PROPERTIES and PROPERTIES[p]["enable_embedding"]
            )
        embedding_property.update(
            representation_inputs(getattr(self.readout_fn, "model_config", {}))
        )
        return list(embedding_property)

    def get_target_property(self) -> list[str]:
        return list(set(self.readout_fn.target_property))

    def _set_target_property(self) -> None:
        from equivariantx.nn import EquivariantLayerNorm

        from .layer_norm import TorchLayerNorm

        self._workspace = None
        targets = self.get_target_property()
        self.flags = ComputeFlag()
        for name in targets:
            setattr(self.flags, f"compute_{name}", True)

        self.compute_first_derivative = any(
            PROPERTIES[p]["first_derivative"] for p in targets
        )
        self.compute_second_derivative = any(
            PROPERTIES[p]["second_derivative"] for p in targets
        )
        self.retain_graph = self.compute_second_derivative
        self.create_graph = self.compute_second_derivative
        for layer in self.readout_fn.modules():
            if isinstance(layer, (TorchLayerNorm, EquivariantLayerNorm)):
                layer.requires_third_derivatives = self.compute_second_derivative

    def reset_target_property(self, target_property: list[str]) -> None:
        assert isinstance(target_property, list)
        if "hessian" in target_property:
            target_property = list(
                dict.fromkeys([*target_property, "energy", "forces"])
            )
        self.readout_fn.target_property = target_property
        self._set_target_property()

    def _set_lammps_mliap(self, enable: bool = False) -> None:
        self.lmp = enable

    def get_model_dtype(self) -> torch.dtype:
        return self.model_dtype

    def get_cutoff(self) -> float:
        return float(self.readout_fn.cutoff.item())

    def get_atomic_numbers(self) -> list[int]:
        return [int(z) for z in self.readout_fn.atomic_numbers.cpu().tolist()]

    def get_torch_element(self) -> TorchElement:
        return TorchElement(self.get_atomic_numbers())
