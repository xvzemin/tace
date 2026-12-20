################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Any, Dict, List, Optional

import torch

from ..les import LatentMultipoleEwald
from .basis_change import LESLatentAlphas, LESLatentQuads
from .readout import build_scalar_readout, build_tensor_readout

# Element reference data: ChengUCB/les FixedCharges (CC BY-NC 4.0).
# https://github.com/ChengUCB/les/blob/35b971a650cf30adb84fef7138761e81aa47b3a2/src/les/module/fixedcharges.py
# Z = 0 is a padding entry; the LES default normalization is 0.5.
# fmt: off
LES_TYPICAL_CHARGES = (
    0,
    1, 0,  # Z = 1..2
    1, 2, 3, 4, -3, -2, -1, 0,  # Z = 3..10
    1, 2, 3, 4, 5, -2, -1, 0,  # Z = 11..18
    1, 2, 3, 4, 5, 3, 2, 2, 2, 2, 1, 2, 3, 4, 5, -2, -1, 0,  # Z = 19..36
    1, 2, 3, 4, 5, 6, 7, 3, 3, 2, 1, 2, 3, 2, 3, -2, -1, 0,  # Z = 37..54
    1, 2, 3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 2,  # Z = 55..70
    3, 4, 5, 6, 7, 4, 3, 2, 1, 2, 1, 2, 3, 2, -1, 0,  # Z = 71..86
    1, 2, 3, 4, 5, 6, 5, 4, 3, 3, 3, 3, 3, 3, 3, 2,  # Z = 87..102
    3, 4, 5, 6, 7, 4, 3, 2, 1, 2, 3, 2, 3, 2, -1, 0,  # Z = 103..118
)
# fmt: on


def required_les_irreps(les_arguments: Dict[str, Any]) -> List[str]:
    required = {"0e"}
    if les_arguments.get("use_dipole", False):
        required.add("1o")
    if les_arguments.get("use_quad", False) or (
        les_arguments.get("use_induced_dipole", False)
        and les_arguments.get("use_anisotropic_polarizability", False)
    ):
        required.add("2e")
    return sorted(required)


class TACELES(torch.nn.Module):
    """Predict latent quantities with TACE readouts and pass them to LES."""

    rank_two_dim = 5
    float64_buffers = ("charge_reference",)
    scale = {
        "latent_charges": 0.1,
        "latent_dipoles": 0.1,
        "latent_quads": 0.1,
        "latent_kappas": 0.01,
        "latent_alphas": 0.01,
    }

    def __init__(
        self,
        les_arguments: Dict[str, Any],
        *,
        num_layers: int,
        hidden_channel: List[int],
        bias: bool,
        num_elements: int,
        num_fidelities: int,
        use_alllayer: bool,
        parity: bool | None,
        irreps_in: List[Any],
        atomic_numbers: Optional[torch.Tensor] = None,
        readout_type: str = "mlp",
    ) -> None:
        super().__init__()
        readout_options = {
            "use_charge_reference",
            "use_dipole",
            "use_quad",
            "use_induced_charge",
            "use_induced_dipole",
            "use_anisotropic_polarizability",
            "make_alpha_positive",
            "make_kappa_positive",
        }
        self.les = LatentMultipoleEwald(
            **{
                key: value
                for key, value in les_arguments.items()
                if key not in readout_options
            }
        )

        use_charge_reference = les_arguments.get("use_charge_reference", False)
        if not isinstance(use_charge_reference, bool):
            raise TypeError(
                "use_charge_reference must be bool; True uses the LES references"
            )
        reference = None
        if use_charge_reference:
            if atomic_numbers is None or len(atomic_numbers) != num_elements:
                raise ValueError(
                    "use_charge_reference requires the model's atomic_numbers"
                )
            numbers = torch.as_tensor(atomic_numbers, dtype=torch.long)
            if bool(((numbers < 1) | (numbers >= len(LES_TYPICAL_CHARGES))).any()):
                raise ValueError(
                    "LES charge references cover atomic numbers 1 through 118"
                )
            reference = (
                0.5
                * torch.tensor(
                    LES_TYPICAL_CHARGES, dtype=torch.float64, device=numbers.device
                )[numbers]
            )
        self.register_buffer("charge_reference", reference)

        readout_kwargs = {
            "readout_type": readout_type,
            "num_layers": num_layers,
            "hidden_channel": hidden_channel,
            "bias": bias,
            "num_elements": num_elements,
            "num_fidelities": num_fidelities,
            "use_alllayer": use_alllayer,
            "parity": parity,
            "irreps_in": irreps_in,
        }
        self.num_layers = num_layers
        self.num_fidelities = num_fidelities
        self.use_alllayer = use_alllayer
        self.latent_charges_readouts = build_scalar_readout(
            irreps_out="0e", **readout_kwargs
        )

        if les_arguments.get("use_dipole", False):
            self.latent_dipoles_readouts = build_tensor_readout(
                irreps_out="1o", **readout_kwargs
            )
        if les_arguments.get("use_quad", False):
            self.latent_quads_readouts = build_tensor_readout(
                irreps_out="2e", **readout_kwargs
            )
            self.latent_quads_basis_change = LESLatentQuads()
        if les_arguments.get("use_induced_charge", False):
            self.latent_kappas_readouts = build_scalar_readout(
                irreps_out="0e", **readout_kwargs
            )
        if les_arguments.get("use_induced_dipole", False):
            self.latent_alphas_readout0s = build_scalar_readout(
                irreps_out="0e", **readout_kwargs
            )
            if les_arguments.get("use_anisotropic_polarizability", False):
                self.latent_alphas_readout2s = build_tensor_readout(
                    irreps_out="2e", **readout_kwargs
                )
                self.latent_alphas_basis_change = LESLatentAlphas()

        self.make_latent_alphas_positive = bool(
            les_arguments.get("make_alpha_positive", False)
        )
        self.make_latent_kappas_positive = bool(
            les_arguments.get("make_kappa_positive", False)
        )

    def _sum_readouts(
        self,
        readouts: torch.nn.ModuleList,
        descriptors: List[torch.Tensor],
        num_atoms_arange: torch.Tensor,
        node_fidelity: torch.Tensor,
        irrep_dim: int,
    ) -> torch.Tensor:
        values = []
        descriptor_indices = range(self.num_layers) if self.use_alllayer else [-1]
        for readout, descriptor_index in zip(readouts, descriptor_indices):
            output = readout(descriptors[descriptor_index], node_fidelity).reshape(
                descriptors[descriptor_index].shape[0],
                self.num_fidelities,
                irrep_dim,
            )
            local_output = output.index_select(0, num_atoms_arange)
            local_fidelity = node_fidelity.index_select(0, num_atoms_arange)
            local_indices = torch.arange(
                num_atoms_arange.numel(),
                device=num_atoms_arange.device,
                dtype=torch.int64,
            )
            values.append(local_output[local_indices, local_fidelity])
        output = torch.stack(values, dim=0).to(torch.float64).sum(dim=0)
        return output.squeeze(-1) if irrep_dim == 1 else output

    def _readout_latent_quantities(
        self,
        descriptors: List[torch.Tensor],
        node_fidelity: torch.Tensor,
        num_atoms_arange: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        latent_charges = self._sum_readouts(
            self.latent_charges_readouts,
            descriptors,
            num_atoms_arange,
            node_fidelity,
            1,
        )
        latent_charges = latent_charges * self.scale["latent_charges"]

        latent_dipoles = None
        if hasattr(self, "latent_dipoles_readouts"):
            latent_dipoles = self._sum_readouts(
                self.latent_dipoles_readouts,
                descriptors,
                num_atoms_arange,
                node_fidelity,
                3,
            )
            latent_dipoles = latent_dipoles * self.scale["latent_dipoles"]

        latent_quads = None
        if hasattr(self, "latent_quads_readouts"):
            latent_quads = self._sum_readouts(
                self.latent_quads_readouts,
                descriptors,
                num_atoms_arange,
                node_fidelity,
                self.rank_two_dim,
            )
            latent_quads = self.latent_quads_basis_change(
                latent_quads.new_zeros(latent_quads.shape[0]), latent_quads
            )
            latent_quads = latent_quads * self.scale["latent_quads"]

        latent_kappas = None
        if hasattr(self, "latent_kappas_readouts"):
            latent_kappas = self._sum_readouts(
                self.latent_kappas_readouts,
                descriptors,
                num_atoms_arange,
                node_fidelity,
                1,
            )
            latent_kappas = latent_kappas * self.scale["latent_kappas"]
            if self.make_latent_kappas_positive:
                latent_kappas = latent_kappas.square()

        latent_alphas = None
        if hasattr(self, "latent_alphas_readout0s"):
            latent_alphas = self._sum_readouts(
                self.latent_alphas_readout0s,
                descriptors,
                num_atoms_arange,
                node_fidelity,
                1,
            )
            if hasattr(self, "latent_alphas_readout2s"):
                latent_alpha2 = self._sum_readouts(
                    self.latent_alphas_readout2s,
                    descriptors,
                    num_atoms_arange,
                    node_fidelity,
                    self.rank_two_dim,
                )
                latent_alphas = self.latent_alphas_basis_change(
                    latent_alphas, latent_alpha2
                )
            latent_alphas = latent_alphas * self.scale["latent_alphas"]
            if self.make_latent_alphas_positive:
                if latent_alphas.ndim == 1:
                    latent_alphas = latent_alphas.square()
                else:
                    latent_alphas = torch.matmul(
                        latent_alphas, latent_alphas.transpose(-1, -2)
                    )

        return (
            latent_charges,
            latent_dipoles,
            latent_quads,
            latent_alphas,
            latent_kappas,
        )

    def forward(
        self,
        *,
        descriptors: List[torch.Tensor],
        node_fidelity: torch.Tensor,
        num_atoms_arange: torch.Tensor,
        positions: torch.Tensor,
        lattice: torch.Tensor,
        batch: torch.Tensor,
        external_field: Optional[torch.Tensor] = None,
        pbc: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
        node_type: Optional[torch.Tensor] = None,
        prepared: Optional[dict] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        if prepared is not None:
            num_atoms_arange = prepared["les_nodes"]
        (
            latent_charges,
            latent_dipoles,
            latent_quads,
            latent_alphas,
            latent_kappas,
        ) = self._readout_latent_quantities(
            descriptors, node_fidelity, num_atoms_arange
        )
        if self.charge_reference is not None:
            if node_type is None:
                raise ValueError(
                    "node_type is required when use_charge_reference is enabled"
                )
            indices = node_type.index_select(0, num_atoms_arange)
            latent_charges = latent_charges + self.charge_reference[indices]
        base_positions = positions
        positions = positions.index_select(0, num_atoms_arange)
        batch = batch.index_select(0, num_atoms_arange)
        result = self.les(
            positions=positions,
            cell=lattice,
            pbc=pbc,
            batch=batch,
            total_charge=total_charge,
            latent_charges=latent_charges,
            latent_dipoles=latent_dipoles,
            latent_quads=latent_quads,
            latent_alphas=latent_alphas,
            latent_kappas=latent_kappas,
            e_ext=external_field,
            compute_bec=False,
            prepared=prepared,
        )
        if self.les.compute_bec:
            result["BEC"] = self.les.born_effective_charges(
                result["latent_charges"],
                result["latent_dipoles"],
                base_positions,
                lattice,
                batch,
                self.les.boundaries(lattice, pbc),
                num_atoms_arange,
            )
        return {
            "les_energy": result["E_lr"],
            "les_latent_charges": result["latent_charges"],
            "les_latent_dipoles": result["latent_dipoles"],
            "les_latent_quads": result["latent_quads"],
            "les_latent_alphas": result["latent_alphas"],
            "les_latent_kappas": latent_kappas,
            "les_born_effective_charges": result["BEC"],
        }
