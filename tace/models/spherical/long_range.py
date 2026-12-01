################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
import sys
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

import torch
from e3nn import o3

from ..lammps import Graph
from ..time_reversal import make_irrep
from .basis_change import LESLatentAlphas, LESLatentQuads
from .readout import build_scalar_readout, build_tensor_readout

# === Shared long-range utilities ==============================================


def check_long_range(config: dict, target_property: list[str]) -> None:
    """Validate long-range energy heads against the requested properties.

    Parameters
    ----------
    config : dict
        Merged ``long_range`` configuration.
    target_property : list of str
        Model targets.

    Examples
    --------
    >>> check_long_range({"les": {"enable": False}, "hyff": {"enable": False}}, [])
    """
    hyff = config["hyff"]
    if not isinstance(hyff, Mapping) or not isinstance(hyff["enable"], bool):
        raise ValueError("Set long_range.hyff.enable to true or false.")
    if hyff["enable"] and config["les"]["enable"]:
        raise ValueError("Enable only one long-range energy: LES or HyFF.")
    if config["les"]["enable"] and "energy" not in target_property:
        raise ValueError("LES requires energy in target_property")
    if hyff["enable"]:
        if set(hyff) != {"enable", "hyff_arguments"} or not isinstance(
            hyff["hyff_arguments"], Mapping
        ):
            raise ValueError("Set HyFF options under long_range.hyff.hyff_arguments.")
        TACEHyFF.check_targets(target_property)


# === LES ======================================================================


def is_periodic_charge_only_les(head: torch.nn.Module) -> bool:
    """Whether the live head uses the reviewed field-free LES 0.2.0 charge solver.

    This checks the head, not its enclosing model, graph boundary conditions or
    any particular reciprocal-grid layout. It does not import optional LES for
    non-LES models.
    """
    if type(head) is not TACELES:
        return False
    package = sys.modules.get("les")
    if getattr(package, "__version__", None) != "0.2.0" or type(
        head.les
    ) is not getattr(package, "Les", None):
        return False
    from les.module import Ewald_vectorized

    solver = head.les.ewald
    return (
        type(solver) is Ewald_vectorized
        and head.les.is_periodic is True
        and solver.is_periodic is True
        and getattr(head.les, "geometry_precision", False)
        and not any(
            getattr(head.les, k, False)
            for k in (
                "compute_bec",
                "use_atomwise",
                "use_atomic_alpha",
                "use_fixed_atomic_charges",
                "use_epsilon_r_scaling",
            )
        )
        and not solver.use_epsilon_r_scaling
        and not any(
            hasattr(head, k)
            for k in (
                "latent_dipoles_readouts",
                "latent_quads_readouts",
                "latent_kappas_readouts",
                "latent_alphas_readout0s",
                "latent_alphas_readout2s",
            )
        )
        and not {
            "_solve",
            "_run_les",
            "_les_options",
            "_sum_readouts",
            "_readout_latent_quantities",
        }.intersection(vars(head))
        and "compute_potential_triclinic" not in vars(solver)
        and not any("forward" in vars(m) for m in (head, head.les, solver))
        and not any(
            m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
            for m in head.modules()
        )
    )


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

    batch_external_field = True
    rank_two_dim = 5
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
    ) -> None:
        super().__init__()
        try:
            from les import Les
        except ImportError as error:
            raise ImportError(
                "LES is required but could not be imported. "
                "Please install the version of LES specified by TACE. "
                "TACE guide: https://tace.readthedocs.io/en/latest/guide/les.html "
                "LES repository: https://github.com/ChengUCB/les"
            ) from error
        self.les = Les(les_arguments=les_arguments)
        self.les.geometry_precision = True

        readout_kwargs = {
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

    def _les_options(self) -> Dict[str, Any]:
        return {
            "compute_energy": True,
            "compute_bec": bool(getattr(self.les, "compute_bec", False)),
            "bec_output_index": getattr(self.les, "bec_output_index", None),
        }

    def _solve(self, **kwargs) -> Dict[str, Optional[torch.Tensor]]:
        return self.les(**kwargs)

    def _run_les(
        self,
        *,
        atomic_numbers: torch.Tensor,
        latent_charges: torch.Tensor,
        latent_dipoles: Optional[torch.Tensor],
        latent_quads: Optional[torch.Tensor],
        latent_alphas: Optional[torch.Tensor],
        latent_kappas: Optional[torch.Tensor],
        positions: torch.Tensor,
        lattice: torch.Tensor,
        batch: torch.Tensor,
        external_field: Optional[torch.Tensor],
    ) -> Dict[str, Optional[torch.Tensor]]:
        common = self._les_options()
        if external_field is None or not self.batch_external_field:
            return self._solve(
                atomic_numbers=atomic_numbers,
                latent_charges=latent_charges,
                latent_dipoles=latent_dipoles,
                latent_quads=latent_quads,
                latent_alphas=latent_alphas,
                latent_kappas=latent_kappas,
                positions=positions,
                cell=lattice,
                batch=batch,
                e_ext=None if external_field is None else external_field[0],
                **common,
            )

        split_common = dict(common)
        split_common["compute_bec"] = False
        graph_results: List[tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]] = []
        for graph_index in range(lattice.shape[0]):
            mask = batch == graph_index
            local_batch = torch.zeros(
                int(mask.sum()), device=batch.device, dtype=torch.int64
            )
            result = self._solve(
                atomic_numbers=atomic_numbers[mask],
                latent_charges=latent_charges[mask],
                latent_dipoles=(
                    latent_dipoles[mask] if latent_dipoles is not None else None
                ),
                latent_quads=latent_quads[mask] if latent_quads is not None else None,
                latent_alphas=(
                    latent_alphas[mask] if latent_alphas is not None else None
                ),
                latent_kappas=(
                    latent_kappas[mask] if latent_kappas is not None else None
                ),
                positions=positions[mask],
                cell=lattice[graph_index : graph_index + 1],
                batch=local_batch,
                e_ext=external_field[graph_index],
                **split_common,
            )
            graph_results.append((mask, result))

        output: Dict[str, Optional[torch.Tensor]] = {}
        output["E_lr"] = torch.cat(
            [result["E_lr"] for _, result in graph_results], dim=0
        )
        for key in (
            "latent_charges",
            "latent_dipoles",
            "latent_quads",
            "latent_alphas",
        ):
            first = next(
                (result[key] for _, result in graph_results if result[key] is not None),
                None,
            )
            if first is None:
                output[key] = None
                continue
            combined = first.new_empty((positions.shape[0], *first.shape[1:]))
            for mask, result in graph_results:
                value = result[key]
                if value is not None:
                    combined[mask] = value
            output[key] = combined

        output["BEC"] = None
        if common["compute_bec"]:
            output["BEC"] = self.les.bec(
                q=output["latent_charges"],
                u=output["latent_dipoles"],
                r=positions,
                cell=lattice,
                batch=batch,
                output_index=common["bec_output_index"],
            )
        return output

    def forward(
        self,
        *,
        descriptors: List[torch.Tensor],
        node_fidelity: torch.Tensor,
        num_atoms_arange: torch.Tensor,
        positions: torch.Tensor,
        lattice: torch.Tensor,
        batch: torch.Tensor,
        atomic_numbers: torch.Tensor,
        external_field: Optional[torch.Tensor] = None,
        pbc: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        (
            latent_charges,
            latent_dipoles,
            latent_quads,
            latent_alphas,
            latent_kappas,
        ) = self._readout_latent_quantities(
            descriptors, node_fidelity, num_atoms_arange
        )
        positions = positions.index_select(0, num_atoms_arange)
        batch = batch.index_select(0, num_atoms_arange)
        atomic_numbers = atomic_numbers.index_select(0, num_atoms_arange)
        if bool(getattr(self.les, "compute_bec", False)) and latent_dipoles is not None:
            latent_dipoles = latent_dipoles + 0.0 * positions.sum()

        lattice_les = lattice.clone()
        if pbc is not None:
            nonperiodic = ~pbc.to(torch.bool).any(dim=-1)
            lattice_les[nonperiodic] = 0.0

        result = self._run_les(
            atomic_numbers=atomic_numbers,
            latent_charges=latent_charges,
            latent_dipoles=latent_dipoles,
            latent_quads=latent_quads,
            latent_alphas=latent_alphas,
            latent_kappas=latent_kappas,
            positions=positions,
            lattice=lattice_les,
            batch=batch,
            external_field=external_field,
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


# === HyFF =====================================================================


class TACEHyFF(torch.nn.Module):
    """Evaluate HyFF electrostatics and optional dispersion from final node features.

    Parameters
    ----------
    irreps_in : e3nn.o3.Irreps
        Last-layer node irreps in multiplicity-first layout.
    chemical_channels : int
        Width of the main element embedding before its projection.
    atomic_numbers : list of int
        Atomic numbers supported by the model.
    cutoff : float
        Graph cutoff in angstroms.
    hyff_arguments : dict
        HyFF V1.5 long-range mode, switch and solver options.

    Examples
    --------
    >>> head = TACEHyFF(o3.Irreps("8x0e"), 8, [1, 8], 6.0, {})  # requires HyFF
    >>> head.physical_lr.sigma_spme
    1.6
    """

    @staticmethod
    def check_targets(targets: list[str]) -> None:
        """Validate the targets of a global HyFF energy head.

        Parameters
        ----------
        targets : list of str
            Model targets, including total energy.

        Examples
        --------
        >>> TACEHyFF.check_targets(["energy", "forces", "stress"])
        """
        if "energy" not in targets:
            raise ValueError("HyFF requires energy in target_property.")
        if {"edge_forces", "atomic_virials", "atomic_stresses"}.intersection(targets):
            raise ValueError(
                "HyFF does not decompose its global energy over local edges."
            )

    @staticmethod
    def required_irreps(options: dict) -> list[str]:
        """Return the final node irreps for a HyFF head.

        Parameters
        ----------
        options : dict
            Long-range options under ``hyff_arguments``.

        Returns
        -------
        list of str
            Required scalar and optional polar-vector irreps.

        Examples
        --------
        >>> TACEHyFF.required_irreps({"long_range_mode": "spme_qeq_dipole_bj"})
        ['0e', '1o']
        """
        mode = options.get("long_range_mode", "periodic_ewald")
        if mode == "periodic_ewald":
            return ["0e"]
        if mode == "spme_qeq_dipole_bj":
            return ["0e", "1o"]
        raise ValueError(f"Unknown HyFF long_range_mode: {mode!r}.")

    def __init__(
        self,
        irreps_in: o3.Irreps,
        chemical_channels: int,
        atomic_numbers: list[int],
        cutoff: float,
        hyff_arguments: dict,
    ) -> None:
        super().__init__()
        options = {k: v for k, v in hyff_arguments.items() if v is not None}
        self.use_dipoles = "1o" in self.required_irreps(options)
        options.pop("long_range_mode", None)
        layout = {ir: (mul, s) for (mul, ir), s in zip(irreps_in, irreps_in.slices())}
        hidden, self.scalar_slice = layout.get(make_irrep(0, 1), (0, None))
        if hidden < 2:
            raise ValueError(
                "The HyFF head requires at least two invariant scalar channels."
            )
        vector_channels, self.vector_slice = 0, None
        if self.use_dipoles:
            if make_irrep(1, -1) not in layout:
                raise ValueError("HyFF atomic dipoles require a final 1o node block.")
            vector_channels, self.vector_slice = layout[make_irrep(1, -1)]

        self.ewald_k_cut = options.pop("ewald_k_cut", None)
        if self.ewald_k_cut is not None and (
            self.use_dipoles or not 0 < self.ewald_k_cut < math.inf
        ):
            raise ValueError(
                "A positive finite ewald_k_cut applies only to periodic_ewald."
            )
        self.cutoff = options.pop("local_cutoff", cutoff)
        if not 0 < self.cutoff <= cutoff:
            raise ValueError(
                "HyFF local_cutoff must be positive and within the graph cutoff."
            )
        switch = options.pop("switch", "c2" if self.use_dipoles else "c3")
        options.setdefault("switch_width", min(1.0, self.cutoff))
        options.setdefault("sigma_spme", 1.15 if self.use_dipoles else 1.6)
        options.setdefault("use_dispersion", self.use_dipoles)
        if not isinstance(options["use_dispersion"], bool):
            raise ValueError("HyFF use_dispersion must be true, false or null.")
        if "use_dipoles" in options:
            raise ValueError(
                "Select HyFF atomic dipoles with long_range_mode=spme_qeq_dipole_bj."
            )
        options.setdefault("max_z", max(atomic_numbers))
        if (
            not isinstance(options["max_z"], int)
            or not max(atomic_numbers) <= options["max_z"] <= 118
        ):
            raise ValueError(
                "HyFF max_z must cover the model elements and be at most 118."
            )
        if not 0 < options["switch_width"] <= self.cutoff:
            raise ValueError(
                "HyFF switch_width must be positive and at most local_cutoff."
            )
        for name in (
            "sigma_spme",
            "spme_spacing",
            "charge_bound",
            "dipole_bound",
            "disp_r0",
            "periodic_disp_cutoff",
        ):
            if name in options and not 0 < options[name] < math.inf:
                raise ValueError(f"HyFF {name} must be positive and finite.")
        if "qeq_eta0" in options and not 0 <= options["qeq_eta0"] < math.inf:
            raise ValueError("HyFF qeq_eta0 must be nonnegative and finite.")
        for name, minimum in (("dense_chunk_rows", 1), ("dense_chunk_threshold", 0)):
            if name in options and (
                type(options[name]) is not int or options[name] < minimum
            ):
                raise ValueError(f"HyFF {name} must be an integer >= {minimum}.")
        try:
            from hyff.models.hyff_next import ConservativeLongRange
            from hyff.models.switches import shell_switch
        except ImportError as error:
            raise ImportError(
                "long_range.hyff requires the official HyFF V1.5 package. "
                "See https://tace.readthedocs.io/en/latest/install/install.html#hyff"
            ) from error
        self.switch = shell_switch(switch)
        self.physical_lr = ConservativeLongRange(
            hidden,
            chemical_channels,
            vector_channels,
            local_cutoff=self.cutoff,
            use_dipoles=self.use_dipoles,
            **options,
        )

    def _global_energy(self, pos, cell, pbc, batch, q, b6, mu):
        from hyff.models.periodic_ewald import (
            batched_periodic_dispersion_energy,
            batched_periodic_ewald_energy,
        )

        lr = self.physical_lr
        n_graphs = len(cell)
        periodic = pbc.all(-1)
        if bool((pbc.any(-1) != periodic).any()):
            raise ValueError(
                "HyFF requires each graph to be fully periodic or fully isolated."
            )
        if not bool(periodic.any()):
            return lr._isolated_all_pairs(pos, q, b6, mu, batch, n_graphs)

        def ewald(x, cells, charges, dispersion, ids, *, mesh=False):
            groups = len(cells)
            if mesh:
                energy = lr._periodic_single_system(x, cells, charges, None, None)
            elif groups == 1:
                from hyff.models.flagship.model import dense_ewald_single

                energy = dense_ewald_single(
                    x, cells, charges, lr.sigma_spme, self.ewald_k_cut
                )
            else:
                energy = batched_periodic_ewald_energy(
                    x,
                    cells,
                    charges,
                    ids,
                    groups,
                    sigma=lr.sigma_spme,
                    k_cut=self.ewald_k_cut,
                )
            if dispersion is not None:
                energy = energy + batched_periodic_dispersion_energy(
                    x,
                    cells,
                    dispersion,
                    ids,
                    groups,
                    s6=lr.disp_s6,
                    r0=lr.disp_r0_pow6 ** (1 / 6),
                    r_cut=lr.periodic_disp_cutoff,
                )
            return energy

        # Direct reciprocal sums switch to the upstream mesh solver for large cells.
        if not self.use_dipoles:
            k_cut = self.ewald_k_cut or 6.325 / lr.sigma_spme
            modes = cell.detach().double().det().abs() * (k_cut**3 / (12 * math.pi**2))
            if bool(periodic.all()) and float(modes.sum()) <= (
                200_000 if n_graphs == 1 else 500_000
            ):
                return ewald(pos, cell, q, b6, batch)
        values = []
        for i in range(n_graphs):
            mask = batch == i
            x, charge = pos[mask], q[mask]
            b = b6[mask] if b6 is not None else None
            dipole = mu[mask] if mu is not None else None
            ids = torch.zeros_like(charge, dtype=torch.long)
            if not bool(periodic[i]):
                value = lr._isolated_all_pairs(x, charge, b, dipole, ids, 1)
            elif self.use_dipoles:
                value = lr._periodic_single_system(
                    x, cell[i : i + 1], charge, b, dipole
                )
            else:
                value = ewald(
                    x, cell[i : i + 1], charge, b, ids, mesh=float(modes[i]) > 200_000
                )
            values.append(value)
        return torch.cat(values)

    def forward(
        self,
        descriptor: torch.Tensor,
        chemistry: torch.Tensor,
        atomic_numbers: torch.Tensor,
        graph: Graph,
        data: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | None]:
        """Evaluate the long-range energy in eV.

        Parameters
        ----------
        descriptor : torch.Tensor
            Final node features, shape ``(N, irreps_in.dim)``.
        chemistry : torch.Tensor
            Initial element features, shape ``(N, chemical_channels)``.
        atomic_numbers : torch.Tensor
            Atomic numbers, shape ``(N,)``.
        graph : Graph
            TACE graph with edge lengths and cell vectors in angstroms.
        data : dict
            Positions, edge indices, atom-to-graph indices and optional PBC and total charge.

        Returns
        -------
        dict
            Graph energies, latent atomic charges and optional Cartesian dipoles and BJ amplitudes.
        """
        if graph.lmp:
            raise ValueError(
                "HyFF needs complete structures; ML-IAP domain decomposition is not supported."
            )
        lr = self.physical_lr
        # Both the positions and the cell must follow the strain used for stress.
        pos, cell = data["positions"], graph.lattice
        batch, n_graphs = data["batch"], graph.num_graphs
        pbc = data.get("pbc")
        if pbc is None:
            pbc = cell.detach().ne(0).any(dim=(-2, -1))[:, None].expand(-1, 3)
        else:
            pbc = pbc.reshape(n_graphs, 3).bool()
        scalar = descriptor[:, self.scalar_slice].to(lr.norm.weight.dtype)
        vector = (
            None
            if self.vector_slice is None
            else descriptor[:, self.vector_slice]
            .reshape(len(descriptor), -1, 3)
            .transpose(1, 2)
        )
        total_charge = data.get("total_charge")
        if total_charge is None:
            total_charge = pos.new_zeros(n_graphs)
        src, dst = data["edge_index"]
        r = graph.edge_length.reshape(-1)
        with torch.autocast(device_type=pos.device.type, enabled=False):
            q, charging, b6, mu = lr.predict_atomic_multipoles(
                scalar,
                vector,
                chemistry,
                scalar.new_zeros((len(scalar), 2)),
                atomic_numbers,
                batch,
                total_charge,
                n_graphs,
            )
            envelope = self.switch(r, self.cutoff, lr.switch_width) * (
                (src != dst) | (r != 0)
            )
            short = lr._short_range_element_coulomb_correction(
                q, atomic_numbers, src, dst, r, envelope
            )
            energy = pos.new_zeros(n_graphs, dtype=torch.float64).index_add(
                0, batch, charging.double()
            )
            energy = energy.index_add(0, batch[dst], short.double())
            energy = energy + self._global_energy(pos, cell, pbc, batch, q, b6, mu)
        return {
            "hyff_energy": energy,
            "hyff_latent_charges": q,
            "hyff_latent_dipoles": mu,
            "hyff_dispersion_amplitudes": b6,
        }
