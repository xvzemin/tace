################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Atomic forces and stress from one derivative per directed displacement."""

import torch

from tace.execution.compile.wrapper import FlatTorchModel
from tace.models.utils import compute_forces_stress_from_edge_forces


class FlatEdgeForceModel(FlatTorchModel):
    """Differentiate a local energy once with respect to its directed edge vectors."""

    independent_efs = True

    def _prepare_graph(self, data):
        return super()._prepare_graph(data, edge_derivatives=True)

    def _first_derivatives(self, data, graph, energy):
        derivative = torch.autograd.grad(energy.sum(), graph.edge_vector)[0]
        forces, stress = compute_forces_stress_from_edge_forces(
            derivative,
            graph.edge_vector,
            data["edge_index"],
            data["batch"],
            data["lattice"],
            data.get("pbc"),
        )
        return {"forces": forces, "stress": stress}


class FlatDomainForceModel(FlatEdgeForceModel):
    """Differentiate only the atomic energies owned by each spatial domain."""

    extra_input_keys = ("energy_owner",)

    def forward(self, *inputs):
        data = dict(zip(self.input_keys, inputs, strict=True))
        graph = self._prepare_graph(data)
        node_energy = self.readout_fn(data, graph)["node_energy"]
        owned = torch.where(data["energy_owner"], node_energy, 0.0)
        energy = owned.new_zeros(data["ptr"].size(0) - 1).index_add(
            0, data["batch"], owned
        )
        out = {"energy": energy, "node_energy": owned}
        if self.compute_forces or self.compute_stress:
            out.update(self._first_derivatives(data, graph, energy))
        return tuple(out[key] for key in self.output_keys)
