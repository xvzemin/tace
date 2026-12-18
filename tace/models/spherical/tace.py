################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Any, Dict, List, Union

import torch
from e3nn import o3
from torch.fx.experimental.symbolic_shapes import statically_known_true

from equivariantx.o3 import harmonic_irreps
from tace.dataset.quantity import PROPERTIES
from tace.utils.torch_scatter import scatter_sum

from ..blocks import AtomicEnergy, ScaleShift
from ..hessian import AcousticSumRule
from ..short_range import Attenuation, NLHBasis, ZBLBasis
from ..time_reversal import with_natural_parity
from ..utils import compute_fixed_charge_dipole, get_target_irreps, stress_from_virials
from .basis_change import DirectPolarizability, DirectVirials
from .default import check_model_config
from .les import TACELES, required_les_irreps
from .paths import to_possible_tp_irreps
from .prod import resolve_product_type
from .readout import (
    DirectHessianReadout,
    build_element_scalar_readout,
    build_scalar_readout,
    build_tensor_readout,
)
from .representation import NodeRepresentation, PairRepresentation


def sum_node_energy(
    energy: torch.Tensor, batch: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    """Sum scalar node energies for each structure in a batch."""
    # A symbolic graph count can be one on a later call. Keep the general
    # scatter then; specializing this branch would introduce a shape guard.
    if statically_known_true(num_graphs == 1):
        return energy.sum().reshape(1)
    return scatter_sum(energy, batch, dim=0, dim_size=num_graphs)


class SphericalTACE(torch.nn.Module):
    rank_two_dim = 5
    float64_buffers = ("cutoff",)

    def __init__(
        self,
        Lmax: int,
        lmax: int,
        num_layers: int,
        num_channel: int,
        cutoff: float,
        statistics: List[Dict],
        target_property: List[str],
        max_neighbors: Union[int, None],
        fidelity: Dict,
        node_embedding: Dict,
        edge_embedding: Dict,
        edge_update: Dict,
        radial_basis: Dict,
        atomic_basis: Dict,
        product_basis: Dict,
        readout_emlp: Dict,
        scale_shift: Dict,
        short_range: Dict,
        long_range: Dict,
        universal_embedding: Dict,
        angular_basis: Dict = {},
        node_update: Dict = {},
        special: Dict = {},
        resnet: Dict = {},
        layer_norm: Dict = {},
        parity: bool | None = None,
        mmax: int = 2,
        dropout: Dict = {},
        embedding_property=[],
        atomic_numbers=None,
        mlp_type: str = "mlp_v1",
        sigma_reparam: bool = False,
        compile_backend: str = "inductor",
        _tece_oam_rra: bool = False,
        **kwargs,
    ):
        if "type" in product_basis:
            product_basis = {
                **product_basis,
                "type": resolve_product_type(product_basis["type"]),
            }
        cfg = {
            k: v
            for k, v in locals().items()
            if k not in ("self", "kwargs") and not k.startswith("_")
        }
        cfg.update(kwargs)
        self.model_config = cfg
        self.model_config["_target_"] = "tace.models.SphericalTACE"
        cfg = check_model_config(cfg)
        super().__init__()
        self.compile_backend = compile_backend or "inductor"

        # === Will be called by other module ===
        self.fidelity = cfg["fidelity"]
        self.num_fidelities = len(cfg["fidelity"])
        self.max_neighbors = cfg["max_neighbors"]
        self.target_property = cfg["target_property"]
        self.num_layers = cfg["num_layers"]
        self.statistics = cfg["statistics"]
        self.special = cfg["special"]
        self.embedding_property = (
            cfg["invariant_property"] + cfg["equivariant_property"]
        )
        self.register_buffer("cutoff", torch.tensor(cfg["cutoff"], dtype=torch.float64))
        self.register_buffer(
            "atomic_numbers", torch.tensor(cfg["atomic_numbers"], dtype=torch.int64)
        )

        # === Will be called by in this module ===
        self.use_alllayer = cfg["readout_emlp"]["use_alllayer"]
        self.num_elements = len(cfg["atomic_numbers"])
        self.num_channel = cfg["num_channel"]
        self.scale_zbl = cfg["scale_shift"]["scale_zbl"]

        # === Will be used in __init__ ===
        target_irreps = get_target_irreps(self.target_property, parity=cfg["parity"])
        nemora = cfg["long_range"]["nemora"]
        degree = cfg["Lmax"] if nemora["Lmax"] is None else nemora["Lmax"]
        if nemora["enable"] and self.num_layers - 1 in nemora["layers"]:
            degrees = min(degree, cfg["Lmax"])
            target_irreps.extend(str(ir) for _, ir in harmonic_irreps(degrees))
        les_cfg = cfg["long_range"]["les"]
        if les_cfg["enable"]:
            if "energy" not in self.target_property:
                raise ValueError("LES requires energy in target_property")
            les_arguments = les_cfg["les_arguments"] or {}
            target_irreps.extend(required_les_irreps(les_arguments))
        if cfg["product_basis"]["return_components"] is not None:
            target_irreps.extend(cfg["product_basis"]["return_components"])
        target_irreps = {o3.Irrep(ir) for ir in target_irreps}
        self.target_irreps = o3.Irreps(target_irreps).sort().irreps
        if cfg["parity"] is False:
            self.target_irreps = with_natural_parity(self.target_irreps)
        path_irreps = self.target_irreps
        path_properties = cfg["embedding_property"] + self.embedding_property
        if any(
            name in ("uv_o2_mag", "w6j_mag") for name in cfg["atomic_basis"]["type"]
        ):
            path_properties.append("initial_noncollinear_magmoms")
        for name in path_properties:
            path_irreps += o3.Irreps(PROPERTIES[name]["irreps"])
        self.path_irreps = o3.Irreps({ir for _, ir in path_irreps}).sort().irreps

        # === Representation/Descriptor ===
        covalent_radii = cfg["special"]["covalent_radii"]
        attenuation = (
            Attenuation(covalent_radii)
            if cfg["short_range"]["attenuation"]["enable"]
            else None
        )
        self.representation = NodeRepresentation(
            tece_oam_rra=_tece_oam_rra,
            covalent_radii=covalent_radii,
            attenuation=attenuation,
            num_layers=cfg["num_layers"],
            atomic_numbers=cfg["atomic_numbers"],
            cutoff=cfg["cutoff"],
            avg_num_neighbors=cfg["avg_num_neighbors"],
            magnetic_scale=cfg["magnetic_scale"],
            mmax=cfg["mmax"],
            Lmax=cfg["Lmax"],
            lmax=cfg["lmax"],
            num_channel=cfg["num_channel"],
            mlp_type=cfg["mlp_type"],
            node_embedding=cfg["node_embedding"],
            edge_embedding=cfg["edge_embedding"],
            edge_update=cfg["edge_update"],
            radial_basis=cfg["radial_basis"],
            angular_basis=cfg["angular_basis"],
            atomic_basis=cfg["atomic_basis"],
            product_basis=cfg["product_basis"],
            target_irreps=self.target_irreps,
            path_irreps=self.path_irreps,
            invariant_property=cfg["invariant_property"],
            equivariant_property=cfg["equivariant_property"],
            universal_embedding=cfg["universal_embedding"],
            resnet=cfg["resnet"],
            layer_norm=cfg["layer_norm"],
            dropout=cfg["dropout"],
            parity=cfg["parity"],
        )
        self.use_time_reversal = self.representation.use_time_reversal
        if nemora["enable"]:
            from .nemora import NeuralMultipole

            self.representation.nemora = torch.nn.ModuleDict(
                {
                    str(layer): NeuralMultipole(
                        self.representation.irreps_outs[layer],
                        cfg["cutoff"],
                        nemora["num_channel"]
                        or self.representation.interactions[layer].num_hidden_channel,
                        degree,
                        nemora["correlation"],
                        self.num_fidelities,
                        embedding_channels=cfg["num_channel"],
                        powers=nemora["powers"],
                    )
                    for layer in nemora["layers"]
                }
            )
        if self.representation.use_magnetic_interaction:
            self.embedding_property.append("initial_noncollinear_magmoms")

        if "direct_hessian" in self.target_property:
            irreps_in = self.representation.irreps_outs[-1]
            irreps_sh = harmonic_irreps(cfg["lmax"])
            irreps_hidden = to_possible_tp_irreps(
                irreps_in,
                irreps_sh,
                parity=cfg["parity"],
                lmax=cfg["Lmax"],
                target_irreps=self.path_irreps,
            )
            self.pair_representation = PairRepresentation(
                irreps_in,
                irreps_sh,
                irreps_hidden,
                self.num_channel,
                cfg["atomic_numbers"],
                cfg["special"]["direct_hessian"]["cutoff"],
                cfg["radial_basis"],
                interaction_type=cfg["special"]["direct_hessian"]["interaction_type"],
                covalent_radii=covalent_radii,
                attenuation=attenuation,
                mlp_type=cfg["mlp_type"],
            )

        # === Readout ===
        if self.representation.use_dens:
            assert self.use_alllayer == False
        for_scalar_readout = {
            "readout_type": cfg["readout_emlp"]["type"],
            "num_layers": cfg["num_layers"],
            "hidden_channel": cfg["readout_emlp"]["hidden"],
            "bias": cfg["readout_emlp"]["bias"],
            "num_elements": self.num_elements,
            "num_fidelities": len(cfg["fidelity"]),
            "use_alllayer": self.use_alllayer,
            "parity": cfg["parity"],
            "irreps_in": self.representation.irreps_outs,
        }
        for_tensor_readout = {
            "readout_type": cfg["readout_emlp"]["type"],
            "num_layers": cfg["num_layers"],
            "hidden_channel": cfg["readout_emlp"]["hidden"],
            "bias": cfg["readout_emlp"]["bias"],
            "num_elements": self.num_elements,
            "num_fidelities": len(cfg["fidelity"]),
            "use_alllayer": self.use_alllayer,
            "parity": cfg["parity"],
            "irreps_in": self.representation.irreps_outs,
        }

        if "direct_hessian" in self.target_property:
            self.direct_hessian_readout = DirectHessianReadout(
                self.representation.irreps_outs[-1],
                self.pair_representation.irreps_out,
                self.num_channel,
                self.num_fidelities,
                scalar_act=cfg["atomic_basis"]["scalar_act"],
                tensor_act=cfg["atomic_basis"]["tensor_act"],
                bias=cfg["readout_emlp"]["bias"],
            )
            self.acoustic_sum_rule = AcousticSumRule()

        # === Energy ===
        if "energy" in self.target_property:
            self.energy_readouts = build_scalar_readout(
                irreps_out="0e", **for_scalar_readout
            )
            if (
                cfg["readout_emlp"]["use_one_body_magmoms"]
                and self.representation.use_magnetic_interaction
            ):
                self.one_body_magmoms_readout = build_element_scalar_readout(
                    num_layers=1,
                    hidden_channel=[],
                    bias=False,
                    num_elements=self.num_elements,
                    num_fidelities=len(cfg["fidelity"]),
                    use_alllayer=False,
                    parity=cfg["parity"],
                    irreps_in=[
                        o3.Irreps(
                            f"{self.representation.magnetic_basis.num_mag_radial_basis + 1}x0e"
                        )
                    ],
                    irreps_out="0e",
                )[0]
            if cfg["scale_shift"]["enable"]:
                self.scale_shift = ScaleShift.build_from_config(
                    cfg["statistics"],
                    cfg["scale_shift"],
                    atomic_numbers=cfg["atomic_numbers"],
                )
            self.atomic_energy_layer = AtomicEnergy(
                cfg["atomic_energies"], cfg["atomic_numbers"]
            )
            zbl = cfg["short_range"]["zbl"]
            nlh = cfg["short_range"]["nlh"]
            if zbl["enable"]:
                self.zbl = ZBLBasis(
                    zbl["cutoff_fn"] or cfg["radial_basis"]["cutoff_fn"],
                    zbl["trainable"],
                    cfg["radial_basis"]["polynomial_cutoff"],
                    type=zbl["type"],
                    covalent_radii=covalent_radii,
                )
            if nlh["enable"]:
                self.nlh = NLHBasis(
                    cfg["atomic_numbers"],
                    cfg["cutoff"],
                    type=nlh["type"],
                    covalent_radii=covalent_radii,
                )

        # === Long range ===
        if les_cfg["enable"]:
            self.les = TACELES(
                les_arguments, atomic_numbers=self.atomic_numbers, **for_scalar_readout
            )

        # === Direct Dipolet ===
        if "direct_dipole" in self.target_property:
            self.dipole_readouts = build_tensor_readout(
                irreps_out="1o", **for_tensor_readout
            )

        # === Direct Forces Readout ===
        if "direct_forces" in self.target_property:
            self.direct_forces_readouts = build_tensor_readout(
                irreps_out="1o", **for_tensor_readout
            )

        # === Direct Polarizability ===
        if "direct_polarizability" in self.target_property:
            self.direct_polarizability_readout0s = build_scalar_readout(
                irreps_out="0e", **for_scalar_readout
            )
            self.direct_polarizability_readout2s = build_tensor_readout(
                irreps_out="2e", **for_tensor_readout
            )
            self.direct_polarizability_basis_change = DirectPolarizability()

        # === Direct Virials ===
        if (
            "direct_virials" in self.target_property
            or "direct_stress" in self.target_property
        ):
            self.direct_virials_readout0s = build_scalar_readout(
                irreps_out="0e", **for_scalar_readout
            )
            self.direct_virials_readout2s = build_tensor_readout(
                irreps_out="2e", **for_tensor_readout
            )
            self.direct_virials_basis_change = DirectVirials()

        # === Charges ===
        if "charges" in self.target_property:
            self.predict_charges_method = cfg["special"]["charges"]["method"]
            if self.predict_charges_method == "lagrangian":
                self.chi_readouts = build_scalar_readout(
                    irreps_out="0e", **for_scalar_readout
                )
                self.eta_readouts = build_scalar_readout(
                    irreps_out="0e", **for_scalar_readout
                )
            elif self.predict_charges_method == "uniform_distribution":
                self.charges_readouts = build_scalar_readout(
                    irreps_out="0e", **for_scalar_readout
                )
            else:
                raise ValueError(
                    f"Unknown predict_charges_method: {self.predict_charges_method}. "
                    "Supported methods are ['lagrangian', 'uniform_distribution']."
                )

        # === abs_final_collinear_magmoms ===
        if "abs_final_collinear_magmoms" in self.target_property:
            self.abs_final_collinear_magmoms_readouts = build_scalar_readout(
                irreps_out="0e", **for_scalar_readout
            )

        # === DeNs noise ===
        if self.representation.use_dens:
            self.dens_noise_readouts = build_tensor_readout(
                irreps_out="1o", **for_tensor_readout
            )

        # self.normalizers = torch.nn.ModuleDict()
        # for p in self.target_property:
        #     self.normalizers[p] = Normalizer(
        #         cfg['normalizer'][p].get('mean', 0.0),
        #         cfg['normalizer'][p].get('rmsd', 1.0),
        #     )

        from tace.utils.precision import configure_model_precision

        configure_model_precision(self, torch.get_default_dtype())
        if cfg["sigma_reparam"]:
            from ..sigma_reparam import enable_sigma_reparam

            enable_sigma_reparam(self)

    def readout_fn(
        self,
        data: Dict[str, torch.Tensor],
        graph,
        from_representation: Dict[str, Union[torch.Tensor, None]],
        edge_feats: torch.Tensor | None,
    ) -> Dict[str, Union[torch.Tensor, None]]:

        batch = data["batch"]
        descriptors = from_representation["descriptors"]

        nlocal, _ = graph.lmp_natoms
        num_graphs = graph.num_graphs
        node_fidelity = graph.node_fidelity
        num_atoms_arange = graph.num_atoms_arange
        dtype = torch.float64
        device = graph.positions.device

        D_H = None
        if "direct_hessian" in self.target_property:
            D_H = self.direct_hessian_readout(
                descriptors[-1],
                edge_feats,
                data["ptr"],
                batch,
                node_fidelity,
                data["direct_hessian_pair_index"],
                data["direct_hessian_edge_pairs"],
            )
            D_H = self.acoustic_sum_rule(D_H, data)

        # === Energy ===
        E = None
        e_node = None
        e_base_graph = None
        if "energy" in self.target_property:
            e_list = []
            for ii, energy_readout in enumerate(self.energy_readouts):
                if not self.use_alllayer:
                    ii = -1
                e_list.append(
                    energy_readout(descriptors[ii], node_fidelity)[
                        num_atoms_arange, node_fidelity
                    ]
                )
            e_node = torch.stack(e_list, dim=0).to(torch.float64).sum(dim=0)
            # === ZBL ===
            if hasattr(self, "zbl"):
                e_zbl_node = self.zbl(
                    graph.edge_length,
                    graph.node_type,
                    data["edge_index"],
                    self.atomic_numbers,
                )[num_atoms_arange]
                if self.scale_zbl:
                    e_node = e_node + e_zbl_node
            # === scale and shift ===
            if hasattr(self, "scale_shift"):
                e_node = self.scale_shift(
                    e_node,
                    graph.node_type[num_atoms_arange],
                    data["ptr"],
                    data["edge_index"],
                    data["batch"],
                    node_fidelity,
                )
            if hasattr(self, "zbl") and not self.scale_zbl:
                e_node = e_node + e_zbl_node
            if hasattr(self, "nlh"):
                e_node = (
                    e_node
                    + self.nlh(graph.edge_length, graph.node_type, data["edge_index"])[
                        num_atoms_arange
                    ]
                )
            reference = self.atomic_energy_layer(graph.node_type)
            e_base_node = reference[num_atoms_arange, node_fidelity]
            e_base_graph = sum_node_energy(e_base_node, batch, num_graphs)
            if hasattr(self, "one_body_magmoms_readout"):
                magnetic_radial_basis = from_representation["magnetic_radial_basis"]
                e_node = (
                    e_node
                    + self.one_body_magmoms_readout(
                        torch.cat(
                            (
                                torch.ones_like(magnetic_radial_basis[..., :1]),
                                magnetic_radial_basis,
                            ),
                            dim=-1,
                        ),
                        node_fidelity=node_fidelity,
                        node_type=graph.node_type,
                    )[num_atoms_arange, node_fidelity]
                )
            if "nemora_energy" in from_representation:
                e_node = e_node + from_representation["nemora_energy"]
            e_graph = sum_node_energy(e_node, batch, num_graphs)
            e_node = e_base_node + e_node
            E = e_base_graph + e_graph
            # E = e_graph

        # === Direct Forces ===
        D_F = None
        if "direct_forces" in self.target_property:
            d_f_list = []
            for ii, direct_forces_readout in enumerate(self.direct_forces_readouts):
                if not self.use_alllayer:
                    ii = -1
                d_f_list.append(
                    direct_forces_readout(
                        descriptors[ii],
                        node_fidelity,
                    ).reshape(-1, self.num_fidelities, 3)[
                        num_atoms_arange, node_fidelity, :
                    ]
                )
            D_F = torch.stack(d_f_list, dim=-1).to(torch.float64).sum(dim=-1)

        # === Direct Dipole ===
        D = None
        if "direct_dipole" in self.target_property:
            d_base = compute_fixed_charge_dipole(
                charges=data["charges"],
                positions=data["positions"],
                batch=data["batch"],
                num_graphs=num_graphs,
            )
            d_list = []
            for ii, dipole_readout in enumerate(self.dipole_readouts):
                if not self.use_alllayer:
                    ii = -1
                d_list.append(
                    dipole_readout(
                        descriptors[ii],
                        node_fidelity,
                    ).reshape(-1, self.num_fidelities, 3)[
                        num_atoms_arange, node_fidelity, :
                    ]
                )
            d_node = torch.stack(d_list, dim=-1).to(torch.float64).sum(dim=-1)
            d_graph = scatter_sum(d_node, batch, dim=0, dim_size=num_graphs)
            D = d_base + d_graph

        # === Direct Polarizability ===
        ALPHA = None
        if "direct_polarizability" in self.target_property:
            alpha0_list = []
            alpha2_list = []
            for ii, (polarizability_readout0, polarizability_readout2) in enumerate(
                zip(
                    self.direct_polarizability_readout0s,
                    self.direct_polarizability_readout2s,
                )
            ):
                if not self.use_alllayer:
                    ii = -1
                alpha0_list.append(
                    polarizability_readout0(
                        descriptors[ii],
                    )[num_atoms_arange, node_fidelity]
                )
                alpha2_list.append(
                    polarizability_readout2(
                        descriptors[ii],
                        node_fidelity,
                    ).reshape(-1, self.num_fidelities, self.rank_two_dim)[
                        num_atoms_arange, node_fidelity, :
                    ]
                )
            alpha0_node = torch.stack(alpha0_list, dim=-1).to(torch.float64).sum(dim=-1)
            alpha2_node = torch.stack(alpha2_list, dim=-1).to(torch.float64).sum(dim=-1)
            alpha0_graph = scatter_sum(alpha0_node, batch, dim=0, dim_size=num_graphs)
            alpha2_graph = scatter_sum(alpha2_node, batch, dim=0, dim_size=num_graphs)
            ALPHA = self.direct_polarizability_basis_change(alpha0_graph, alpha2_graph)

        # === Direct Virials and Stress ===
        D_V = None
        D_S = None
        if (
            "direct_virials" in self.target_property
            or "direct_stress" in self.target_property
        ):
            d_v0_list = []
            d_v2_list = []
            for ii, (direct_virials_readout0, direct_virials_readout2) in enumerate(
                zip(self.direct_virials_readout0s, self.direct_virials_readout2s)
            ):
                if not self.use_alllayer:
                    ii = -1
                d_v0_list.append(
                    direct_virials_readout0(
                        descriptors[ii],
                    )[num_atoms_arange, node_fidelity]
                )
                d_v2_list.append(
                    direct_virials_readout2(
                        descriptors[ii],
                    ).reshape(-1, self.num_fidelities, self.rank_two_dim)[
                        num_atoms_arange, node_fidelity, :
                    ]
                )
            d_v0_node = torch.stack(d_v0_list, dim=-1).to(torch.float64).sum(dim=-1)
            d_v2_node = torch.stack(d_v2_list, dim=-1).to(torch.float64).sum(dim=-1)
            d_v0_graph = scatter_sum(d_v0_node, batch, dim=0, dim_size=num_graphs)
            d_v2_graph = scatter_sum(d_v2_node, batch, dim=0, dim_size=num_graphs)
            D_V = self.direct_virials_basis_change(d_v0_graph, d_v2_graph)
            if "direct_stress" in self.target_property:
                D_S = stress_from_virials(D_V, data["lattice"], data.get("pbc"))

        # === Charges ===
        CHARGES = None
        if "charges" in self.target_property:
            if self.predict_charges_method == "lagrangian":
                chi_list = []
                eta_list = []
                for ii, (chi_readout, eta_readout) in enumerate(
                    zip(self.chi_readouts, self.eta_readouts)
                ):
                    if not self.use_alllayer:
                        ii = -1
                    chi_list.append(
                        chi_readout(descriptors[ii])[num_atoms_arange, node_fidelity]
                    )
                    eta_list.append(
                        eta_readout(descriptors[ii])[num_atoms_arange, node_fidelity]
                    )
                chi_node = torch.stack(chi_list, dim=-1).to(torch.float64).sum(dim=-1)
                eta_node = torch.stack(eta_list, dim=-1).to(torch.float64).sum(dim=-1)
                eta_node = torch.hypot(
                    eta_node, torch.tensor(1e-6, device=device, dtype=dtype)
                )
                eta_node = torch.reciprocal(eta_node)
                lambda_graph = (
                    data["total_charge"]
                    + scatter_sum(
                        chi_node * eta_node, batch, dim=-1, dim_size=num_graphs
                    )
                ) / scatter_sum(eta_node, batch, dim=-1, dim_size=num_graphs)
                lambda_node = lambda_graph[batch]
                CHARGES = lambda_node * (eta_node) - (chi_node * eta_node)
            elif self.predict_charges_method == "uniform_distribution":
                c_list = []
                for ii, charges_readout in enumerate(self.charges_readouts):
                    if not self.use_alllayer:
                        ii = -1
                    c_list.append(
                        charges_readout(descriptors[ii])[
                            num_atoms_arange, node_fidelity
                        ]
                    )
                c_node = torch.stack(c_list, dim=-1).to(torch.float64).sum(dim=-1)
                c_graph = scatter_sum(c_node, batch, dim=-1, dim_size=num_graphs)
                c_delta_node = (c_graph - data["total_charge"]) / (
                    data["ptr"][1:] - data["ptr"][:-1]
                )
                CHARGES = c_node + c_delta_node[batch]

        # === ABS_F_C_MAG ===
        ABS_F_C_MAG = None
        if "abs_final_collinear_magmoms" in self.target_property:
            mag_list = []
            for ii, abs_final_collinear_magmoms_readout in enumerate(
                self.abs_final_collinear_magmoms_readouts
            ):
                if not self.use_alllayer:
                    ii = -1
                mag_list.append(
                    torch.abs(
                        abs_final_collinear_magmoms_readout(descriptors[ii])[
                            num_atoms_arange, node_fidelity
                        ]
                    )
                )
            ABS_F_C_MAG = torch.stack(mag_list, dim=-1).to(torch.float64).sum(dim=-1)

        if hasattr(self, "les"):
            les_results = self.les(
                descriptors=descriptors,
                node_fidelity=node_fidelity,
                num_atoms_arange=num_atoms_arange,
                positions=data["positions"],
                lattice=graph.lattice,
                batch=batch,
                external_field=data.get("electric_field"),
                pbc=data.get("pbc"),
                total_charge=data.get("total_charge"),
                node_type=graph.node_type,
                prepared=data if "les_modes" in data else None,
            )
            LES_E = les_results["les_energy"]
            if LES_E is None:
                LES_E = torch.zeros_like(E)
            E += LES_E
        else:
            les_results = {
                "les_energy": None,
                "les_latent_charges": None,
                "les_latent_dipoles": None,
                "les_latent_quads": None,
                "les_latent_alphas": None,
                "les_latent_kappas": None,
                "les_born_effective_charges": None,
            }
            LES_E = None

        scalar_descriptor = None
        if "0e" in self.target_irreps:
            scalar_descriptor_list = []
            for descriptor in descriptors:
                scalar_descriptor_list.append(descriptor[:, : self.num_channel])
            scalar_descriptor = torch.cat(scalar_descriptor_list, dim=-1)

        # === DeNS noise ===
        dens_noise = None
        if self.training and hasattr(self, "dens_noise_readouts"):
            noise_list = []
            for ii, dens_noise_readout in enumerate(self.dens_noise_readouts):
                if not self.use_alllayer:
                    ii = -1
                noise_list.append(
                    dens_noise_readout(
                        descriptors[ii],
                        node_fidelity,
                    ).reshape(-1, self.num_fidelities, 3)[
                        num_atoms_arange, node_fidelity, :
                    ]
                )
            dens_noise = torch.stack(noise_list, dim=-1).to(torch.float64).sum(dim=-1)

        return {
            "energy": E,
            "node_energy": e_node,  # not include les
            # "e_base_graph": e_base_graph,
            "direct_dipole": D,
            "direct_polarizability": ALPHA,
            "direct_forces": D_F,
            "direct_hessian": D_H,
            "direct_virials": D_V,
            "direct_stress": D_S,
            "charges": CHARGES,
            "les_energy": LES_E,
            "les_latent_charges": les_results["les_latent_charges"],
            "les_latent_dipoles": les_results["les_latent_dipoles"],
            "les_latent_quads": les_results["les_latent_quads"],
            "les_latent_alphas": les_results["les_latent_alphas"],
            "les_latent_kappas": les_results["les_latent_kappas"],
            "les_born_effective_charges": les_results["les_born_effective_charges"],
            "scalar_descriptor": scalar_descriptor,
            "abs_final_collinear_magmoms": ABS_F_C_MAG,
            "noise_vec": dens_noise,
        }

    def forward(self, data: Dict[str, torch.Tensor], graph) -> Dict[str, Any]:
        rep = self.representation(data, graph)
        pair_rep = None
        if "direct_hessian" in self.target_property:
            pair_rep = self.pair_representation(
                rep["descriptors"][-1],
                graph.node_type,
                graph.positions,
                data["direct_hessian_pair_index"][:, data["direct_hessian_edge_pairs"]],
                data["direct_hessian_edge_shifts"],
                graph.lattice,
                data["batch"],
            )
        return self.readout_fn(data, graph, rep, pair_rep) | rep
