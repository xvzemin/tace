################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
from typing import Dict, List, Union

import torch
from e3nn import o3

from equivariantx import co3, o2
from equivariantx.nn import indexed_rows
from equivariantx.o3 import SphericalHarmonics, harmonic_irreps, spherical_harmonics
from equivariantx.utils import EdgePairs

from ...dataset.quantity import PROPERTIES
from ...utils.env import (
    acceleration_enabled,
    eqx_backend,
    get_tace_use_dens,
    select_acceleration,
)
from ..layer_norm import get_normalization_layer
from ..linear import e3nnLinear
from ..merge import get_merge_layer
from ..radial import RadialBasis
from ..short_range import Attenuation
from ..time_reversal import supports_time_reversal
from .default import resolve_layer_options
from .edge import (
    EDGE_EMBEDDING,
    EDGE_UPDATE,
    DegreeEdgeEmbedding,
    Element2EdgeEmbedding,
    ElementEdgeEmbedding,
)
from .edge_inter import EDGE_INTERACTION
from .fused import interaction_shells
from .inter import (
    INTERACTION,
    O2CgtpInteraction,
    O3CgtpInteraction,
    O3IctdInteraction,
    UuO2Interaction,
    UvO2Interaction,
)
from .mtace import MagneticBasis, O2MagneticInteraction, O3MagneticWigner6jInteraction
from .node import NODE_EMBEDDING
from .prod import PRODUCT, FullyConnectedSymmetricContraction, PathProduct
from .residual import get_resnet_layer
from .scatter_norm import CutoffScatterNorm
from .tece_oam_rra import BilinearACE, BilinearMoEACE, UvSO2Interaction
from .ue import UniversalEquivariantEmbedding, UniversalInvariantEmbedding


class NodeRepresentation(torch.nn.Module):
    float64_buffers = ("degree_cutoffs",)

    def __init__(
        self,
        num_layers: int,
        atomic_numbers: List[int],
        cutoff: float,
        avg_num_neighbors: float,
        magnetic_scale,
        mmax: int,
        Lmax: int,
        lmax: int,
        num_channel: int,
        target_irreps: o3.Irreps,
        node_embedding: Dict,
        edge_embedding: Dict,
        edge_update: Dict,
        radial_basis: Dict,
        angular_basis: Union[Dict, None],
        atomic_basis: Dict,
        resnet: Dict,
        product_basis: Dict,
        invariant_property: List[str],
        equivariant_property: List[str],
        universal_embedding: Dict,
        layer_norm: Dict,
        dropout: Dict,
        parity: bool | None,
        path_irreps: o3.Irreps | None = None,
        mlp_type: str = "mlp_v1",
        tece_oam_rra: bool = False,
        covalent_radii: dict | None = None,
        attenuation: Attenuation | None = None,
    ):
        super().__init__()
        atomic_basis, product_basis = resolve_layer_options(
            atomic_basis, product_basis, num_layers
        )
        self.model_dtype = torch.get_default_dtype()
        path_irreps = target_irreps if path_irreps is None else path_irreps

        self.num_elements = len(atomic_numbers)
        self.num_channel = num_channel
        self.num_layers = num_layers
        self.invariant_property = list(invariant_property)
        self.equivariant_property = list(equivariant_property)
        self.register_buffer(
            "atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.int64)
        )
        self.use_dens = get_tace_use_dens() == "1"

        # === radial basis ===
        self.radial_basis = RadialBasis(
            cutoff=cutoff,
            atomic_numbers=atomic_numbers,
            num_basis=radial_basis["num_radial_basis"],
            cutoff_fn=radial_basis["cutoff_fn"],
            polynomial_cutoff=radial_basis["polynomial_cutoff"],
            radial_basis=radial_basis["radial_basis"],
            distance_transform=radial_basis["distance_transform"],
            trainable=radial_basis["trainable"],
            apply_cutoff=radial_basis["apply_cutoff"],
            gaussian_width=radial_basis["gaussian_width"],
            lmax=lmax,
            max_eigenvalue=radial_basis["max_eigenvalue"],
            use_interpolation=radial_basis["use_interpolation"],
            covalent_radii=covalent_radii,
        )
        num_radial_basis = self.radial_basis.num_basis
        widths = self.radial_basis.widths

        # === module classes ===
        embedding_type = node_embedding["type"]
        if embedding_type not in NODE_EMBEDDING:
            raise ValueError(
                f"Unknown node_embedding.type: {embedding_type!r}. "
                f"Expected one of {tuple(NODE_EMBEDDING)}."
            )
        interaction_classes = [
            INTERACTION[interaction] for interaction in atomic_basis["type"]
        ]
        self.use_luna = select_acceleration("eqx", "luna", kernel="conv") == "luna"
        if self.use_luna:
            if any(cls is not O3CgtpInteraction for cls in interaction_classes):
                raise ValueError("TACE_USE_LUNA requires spherical cgtp interactions.")
            if widths is not None or edge_embedding["type"] in ("element", "element2"):
                raise ValueError(
                    "TACE_USE_LUNA requires one shared radial MLP without element or element2 weights."
                )
        if tece_oam_rra and (
            product_basis["agnostic"]
            or product_basis["nonlinear"] != "bilinear_gate"
            or any(
                PRODUCT[name] is not FullyConnectedSymmetricContraction
                for name in product_basis["type"]
            )
            or not BilinearMoEACE.matches_stack(
                interaction_classes, num_channel, lmax, mmax
            )
        ):
            raise ValueError(
                "Shared product weights require the TECE-OAM-RRA-1.0 architecture."
            )
        equivalent_cgtp = (O3CgtpInteraction, O2CgtpInteraction, O3IctdInteraction)
        schedule = atomic_basis["cutoff"]
        if schedule is not None and any(
            cls not in equivalent_cgtp for cls in interaction_classes
        ):
            raise ValueError(
                "atomic_basis.cutoff requires cgtp, co3 or o2_cgtp interactions."
            )
        if schedule is not None and len(schedule) > 1:
            self.shell_caps = tuple(cap for _, cap in schedule)
            if self.use_luna:
                self.register_buffer(
                    "harmonic_degrees",
                    torch.tensor(
                        [l for l in range(lmax + 1) for _ in range(2 * l + 1)]
                    ),
                    persistent=False,
                )
            # Each degree ends at the last interval that still includes it.
            self.register_buffer(
                "degree_cutoffs",
                torch.tensor(
                    [
                        max(r for r, cap in schedule if cap >= degree)
                        for degree in range(lmax + 1)
                    ],
                    dtype=torch.float64,
                ),
                persistent=False,
            )
        self.attenuation = attenuation
        if self.attenuation is not None:
            for layer, cls in enumerate(interaction_classes):
                if cls not in equivalent_cgtp:
                    raise ValueError(
                        "Attenuation requires cgtp, co3 or o2_cgtp; "
                        f"layer {layer + 1} uses {atomic_basis['type'][layer]!r}."
                    )
        if widths is not None and any(
            cls not in equivalent_cgtp for cls in interaction_classes
        ):
            raise ValueError(
                f"{radial_basis['radial_basis']} requires harmonic-degree paths: "
                "use cgtp, co3 or o2_cgtp."
            )
        weighted_interactions = (*equivalent_cgtp, UvO2Interaction, UuO2Interaction)
        self.indexed_element_layers = tuple(
            cls in equivalent_cgtp for cls in interaction_classes
        )
        self.first_indexed_layer = next(
            (i for i, indexed in enumerate(self.indexed_element_layers) if indexed),
            None,
        )
        self.reciprocal_radial = (
            edge_update["type"] == "identity"
            and all(cls in weighted_interactions for cls in interaction_classes)
            and edge_embedding["type"]
            in ("identity", "linear", "nonlinear", "element", "element2")
        )
        if edge_embedding["type"] in ("element", "element2") and any(
            cls not in weighted_interactions for cls in interaction_classes
        ):
            raise ValueError(
                "Element edge embedding requires weighted convolution paths in every layer."
            )
        uses_so2_interaction = any(
            issubclass(interaction_cls, UvSO2Interaction)
            for interaction_cls in interaction_classes
        )
        uses_o2_interaction = any(
            issubclass(interaction_cls, (UvO2Interaction, UuO2Interaction))
            for interaction_cls in interaction_classes
        )
        uses_o2_cgtp_interaction = any(
            issubclass(interaction_cls, O2CgtpInteraction)
            for interaction_cls in interaction_classes
        )
        self.use_o3_angular_basis = any(
            not issubclass(interaction_cls, (O2CgtpInteraction, O3IctdInteraction))
            and interaction_cls not in (UvO2Interaction, UuO2Interaction)
            for interaction_cls in interaction_classes
        )
        uses_co3_interaction = any(
            issubclass(cls, O3IctdInteraction) for cls in interaction_classes
        )
        self.use_so2 = uses_so2_interaction
        self.use_o2 = uses_o2_interaction or uses_o2_cgtp_interaction
        self.use_local_frame = uses_so2_interaction or uses_o2_interaction
        self._can_pack_wigner = True
        self._can_skip_wigner = not uses_so2_interaction and not any(
            issubclass(cls, UvO2Interaction) for cls in interaction_classes
        )
        uses_o2_magnetic_interaction = any(
            issubclass(interaction_cls, O2MagneticInteraction)
            for interaction_cls in interaction_classes
        )
        self.use_magnetic_wigner6j = any(
            issubclass(interaction_cls, O3MagneticWigner6jInteraction)
            for interaction_cls in interaction_classes
        )
        uses_magnetic_interaction = (
            uses_o2_magnetic_interaction or self.use_magnetic_wigner6j
        )
        if self.use_magnetic_wigner6j and not angular_basis["use_spin_orbit_coupling"]:
            raise ValueError("w6j_mag requires use_spin_orbit_coupling=True.")
        uses_time_odd_property = any(
            PROPERTIES[name].get("time_reversal", 1) == -1
            for name in self.invariant_property + self.equivariant_property
        )
        self.use_time_reversal = (
            supports_time_reversal()
            and not uses_so2_interaction
            and (uses_magnetic_interaction or uses_time_odd_property)
        )
        if self.use_time_reversal:
            time_odd_scalars = [
                name
                for name in self.invariant_property
                if PROPERTIES[name].get("time_reversal", 1) == -1
            ]
            self.invariant_property = [
                name for name in self.invariant_property if name not in time_odd_scalars
            ]
            self.equivariant_property.extend(time_odd_scalars)
        self.use_magnetic_interaction = uses_magnetic_interaction
        self.use_magnetic_edge_attrs = uses_o2_magnetic_interaction
        self.magnetic_node_irreps_out = None
        self.magnetic_edge_irreps_out = None
        if self.use_magnetic_interaction:
            self.magnetic_basis = MagneticBasis(
                magnetic_scale,
                num_mag_radial_basis=radial_basis["num_mag_radial_basis"],
                Lmax=angular_basis["magnetic_Lmax"],
                atomic_numbers=atomic_numbers,
                time_reversal=self.use_time_reversal,
                use_spin_orbit_coupling=angular_basis["use_spin_orbit_coupling"],
                parity=parity,
                path_irreps=path_irreps,
            )
            self.magnetic_node_irreps_out = self.magnetic_basis.magnetic_node_irreps_out
            self.magnetic_edge_irreps_out = self.magnetic_basis.magnetic_edge_irreps_out

        # === angular basis ===
        if self.use_so2 and Lmax != lmax:
            raise ValueError("Legacy SO2 interactions require Lmax == lmax.")
        if uses_o2_cgtp_interaction and self.use_so2 and mmax != lmax:
            raise ValueError("Mixing o2_cgtp with legacy so2 requires mmax == lmax.")
        if self.use_local_frame:
            wigner_lmax = max(Lmax, lmax)
            if uses_o2_magnetic_interaction:
                wigner_lmax = max(wigner_lmax, self.magnetic_edge_irreps_out.lmax)
            self.o2_angular_basis = o2.WignerD(
                wigner_lmax if uses_o2_cgtp_interaction else mmax,
                wigner_lmax,
                backend=eqx_backend("conv"),
            )
        else:
            self.o2_angular_basis = None
        self.o3_angular_basis = (
            SphericalHarmonics(
                harmonic_irreps(lmax, p=-1),
                normalize=False,
                normalization="component",
                backend=eqx_backend("conv"),
            )
            if self.use_o3_angular_basis
            else None
        )
        self.co3_angular_basis = (
            co3.CartesianHarmonics(
                harmonic_irreps(lmax, p=-1),
                normalize=False,
                normalization="component",
                backend=eqx_backend("conv"),
            )
            if uses_co3_interaction
            else None
        )
        for angular_basis in (
            self.o2_angular_basis,
            self.o3_angular_basis,
            self.co3_angular_basis,
        ):
            if angular_basis is not None:
                angular_basis.geometry_precision = True

        # === node/edge embedding ===
        self.node_embedding = NODE_EMBEDDING[embedding_type](
            atomic_numbers if embedding_type == "periodic_table" else self.num_elements,
            num_channel,
        )
        embed = EDGE_EMBEDDING[edge_embedding["type"]]
        options = dict(
            num_elements=self.num_elements, num_channel=num_channel, bias=False
        )
        if widths is not None and edge_embedding["type"] in ("linear", "nonlinear"):
            self.edge_embedding = DegreeEdgeEmbedding(embed, widths, **options)
            widths = self.edge_embedding.output_widths
        else:
            self.edge_embedding = embed(num_radial_basis=num_radial_basis, **options)

        # === universal embedding ===
        if len(self.invariant_property) > 0:
            self.uie_embedding = UniversalInvariantEmbedding(
                num_channel,
                {
                    k: v
                    for k, v in universal_embedding.items()
                    if k in self.invariant_property
                },
                bias=False,
                mlp_type=mlp_type,
            )

        # === Edge Update ===
        self.edge_updates = torch.nn.ModuleList(
            [
                EDGE_UPDATE[edge_update["type"]](
                    layer=layer,
                    num_layers=num_layers,
                    num_elements=self.num_elements,
                    num_radial_basis=num_radial_basis,
                    edge_embedding_channel=self.edge_embedding.out_dim,
                    num_channel=num_channel,
                )
                for layer in range(num_layers)
            ]
        )

        # === Interaction ===
        for_interactions = {
            "num_layers": num_layers,
            "num_elements": self.num_elements,
            "avg_num_neighbors": avg_num_neighbors,
            "mmax": mmax,
            "Lmax": Lmax,
            "lmax": lmax,
            "num_channel": num_channel,
            "target_irreps": target_irreps,
            "path_irreps": path_irreps,
            "num_radial_basis": num_radial_basis,
            "radial_widths": widths,
            "num_mag_radial_basis": radial_basis["num_mag_radial_basis"],
            "radial_mlp": radial_basis["hidden"],
            "radial_bias": radial_basis["bias"],
            "mlp_type": mlp_type,
            "radial_mlp_norm": radial_basis["mlp_norm"],
            "l1l2": atomic_basis["l1l2"],
            "scatter_norm": atomic_basis["scatter_norm"],
            "correlation": product_basis["correlation"],
            "resnet_type": resnet["type"],
            "resnet_linear_type": resnet["linear_type"],
            "use_first_resnet": resnet["use_first_resnet"],
            "pre_norm_type": layer_norm["pre_norm_type"],
            "norm_eps": layer_norm["eps"],
            "use_first_pre_norm": layer_norm["use_first_pre_norm"],
            "parity": parity,
            "bias": atomic_basis["bias"],
            "stochastic_depth": dropout["stochastic_depth"],
            "num_head": atomic_basis["num_head"],
            "gate_m0": atomic_basis["gate_m0"],
            "scalar_act": atomic_basis["scalar_act"],
            "tensor_act": atomic_basis["tensor_act"],
            "magnetic_edge_irreps": self.magnetic_edge_irreps_out,
            "magnetic_node_irreps": self.magnetic_node_irreps_out,
        }

        self.interactions = torch.nn.ModuleList()
        if len(self.equivariant_property) > 0:
            self.uee_embeddings = torch.nn.ModuleList()
        else:
            self.uee_embeddings = None
        self.products = torch.nn.ModuleList()

        for layer in range(num_layers):
            # === Interaction ===
            self.interactions.append(
                interaction_classes[layer](
                    **for_interactions,
                    layer=layer,
                    num_hidden_channel=atomic_basis["num_hidden_channel"][layer],
                    edge_feats_channel=self.edge_updates[layer].out_dim,
                    nonlinear=atomic_basis["nonlinear"][layer],
                    edge_nonlinear=atomic_basis["edge_nonlinear"][layer],
                    use_target=atomic_basis["use_target"][layer],
                    num_linears=atomic_basis["num_linears"][layer],
                    irreps_in=self.node_embedding.irreps_out
                    if layer == 0
                    else self.products[layer - 1].irreps_out,
                )
            )
            inter_irreps_out = self.interactions[layer].irreps_out
            if hasattr(self, "degree_cutoffs") and not self.use_luna:
                inter = self.interactions[layer]
                if (
                    type(inter) is O3CgtpInteraction
                    and widths is None
                    and not isinstance(self.edge_embedding, ElementEdgeEmbedding)
                ):
                    inter.rejector.prepare_shells(schedule)
                inter.register_buffer(
                    "path_degrees",
                    torch.tensor(
                        [path[1] for path in inter.rejector.instructions],
                        dtype=torch.long,
                    ),
                    persistent=False,
                )

            # === UEE ===
            if self.uee_embeddings is not None:
                self.uee_embeddings.append(
                    UniversalEquivariantEmbedding(
                        irreps_in=inter_irreps_out,
                        num_channel=num_channel,
                        num_elements=len(atomic_numbers),
                        config={
                            k: v
                            for k, v in universal_embedding.items()
                            if k in self.equivariant_property
                        },
                        time_reversal=self.use_time_reversal,
                        parity=parity,
                    ),
                )
                prod_irreps_in = self.uee_embeddings[layer].irreps_out
            else:
                prod_irreps_in = inter_irreps_out

            # === Product ===
            product_cls = PRODUCT[product_basis["type"][layer]]
            if (
                product_cls is FullyConnectedSymmetricContraction
                and product_basis["nonlinear"] is not None
            ):
                product_cls = BilinearMoEACE if tece_oam_rra else BilinearACE
            product_options = {}
            if product_basis.get("use_reduced_path", False):
                if not issubclass(product_cls, PathProduct):
                    raise ValueError("use_reduced_path requires cgtp or nl_cgtp.")
                product_options["use_reduced_path"] = True
            self.products.append(
                product_cls(
                    layer=layer,
                    num_layers=num_layers,
                    num_elements=self.num_elements,
                    Lmax=Lmax,
                    lmax=lmax,
                    num_channel=num_channel,
                    num_hidden_channel=product_basis["num_hidden_channel"][layer],
                    nonlinear=product_basis["nonlinear"],
                    scalar_act=product_basis["scalar_act"],
                    target_irreps=target_irreps,
                    path_irreps=path_irreps,
                    correlation=product_basis["correlation"],
                    l1l2=product_basis["l1l2"],
                    bias=product_basis["bias"],
                    stochastic_depth=dropout["stochastic_depth"],
                    parity=parity,
                    irreps_in=prod_irreps_in,
                    agnostic=product_basis["agnostic"],
                    use_time_reversal=self.use_time_reversal,
                    **product_options,
                )
            )
            self.irreps_out = self.products[-1].irreps_out
            inter = self.interactions[-1]
            if inter.irreps_sc != self.irreps_out:
                inter.irreps_sc = self.irreps_out
                for name, irreps_in in (
                    ("resnetBB", inter.irreps_in),
                    ("resnetAB", inter.irreps_out),
                ):
                    if hasattr(inter, name):
                        setattr(
                            inter,
                            name,
                            get_resnet_layer(
                                irreps_in,
                                self.irreps_out,
                                bias=inter.use_bias,
                                num_elements=inter.num_elements,
                                resnet_type=inter.resnet_linear_type,
                            ),
                        )

        self.num_residuals = sum(
            int(hasattr(inter, "resnetBA"))
            + int(hasattr(inter, "resnetAB") or hasattr(inter, "resnetBB"))
            for inter in self.interactions
        )
        for inter, product in zip(self.interactions, self.products):
            if hasattr(inter, "resnetBA"):
                inter.merge = get_merge_layer(
                    resnet["merge_type"], inter.irreps_out, self.num_residuals
                )
            if hasattr(inter, "resnetAB") or hasattr(inter, "resnetBB"):
                product.merge = get_merge_layer(
                    resnet["merge_type"], product.irreps_out, self.num_residuals
                )

        if isinstance(self.edge_embedding, ElementEdgeEmbedding):
            self.edge_embedding.build_paths(
                inter.rejector for inter in self.interactions
            )
        self.use_cutoff_scatter_norm = any(
            isinstance(inter.scatter_norm, CutoffScatterNorm)
            for inter in self.interactions
        )
        if layer_norm["final_norm_type"] is not None:
            self.final_norm = get_normalization_layer(
                layer_norm["final_norm_type"], self.irreps_out, eps=layer_norm["eps"]
            )

        if self.use_dens:
            self.irreps_forces_sh = harmonic_irreps(lmax=Lmax)
            self.forces_embedding = e3nnLinear(
                self.irreps_forces_sh,
                self.interactions[0].irreps_out,
                bias=True,
            )

    @property
    def irreps_outs(self):
        return [prod.irreps_out for prod in self.products]

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self.model_dtype = next(self.node_embedding.parameters()).dtype
        return self

    @property
    def use_packed_wigner(self) -> bool:
        return (
            getattr(self, "use_local_frame", True)
            and getattr(self, "_can_pack_wigner", False)
            and all(
                interaction.use_eqx
                for interaction in self.interactions
                if isinstance(interaction, UvSO2Interaction)
            )
            and any(
                getattr(interaction, "use_eqx", False)
                for interaction in self.interactions
            )
        )

    def _spatial_frames(self, data, graph):
        skip_wigner = getattr(self, "_can_skip_wigner", False) and all(
            interaction.use_eqx
            for interaction in self.interactions
            if isinstance(interaction, UuO2Interaction)
        )
        if not getattr(self, "use_local_frame", self.use_so2 or self.use_o2):
            return None, None
        if skip_wigner:
            # Direction-only consumers normally construct their own geometry.
            # An installed stack schedule may instead supply one packed frame.
            producer = getattr(self, "_shared_direction_frame", None)
            packed = None if producer is None else producer(self, graph)
            return packed, packed
        if getattr(self, "use_packed_wigner", False) and (
            not self.use_so2
            or (graph.edge_vector.is_cuda and eqx_backend("conv") == "cuda")
        ):
            packed = self.o2_angular_basis.forward_packed(graph.edge_vector)
            return packed, packed
        return self.o2_angular_basis(graph.edge_vector)

    def forward(self, data: Dict[str, torch.Tensor], graph) -> Dict[str, torch.Tensor]:

        node_type = graph.node_type
        node_type_local = node_type[: graph.lmp_natoms[0]] if graph.lmp else node_type

        # === edge initialize (radial) ===
        pairs = (
            EdgePairs(data["edge_pair_rows"], data["edge_pair_inverse"])
            if "edge_pair_rows" in data
            else None
        )
        radial_index = (
            data["edge_index"]
            if pairs is None
            else data["edge_index"][:, pairs.representatives]
        )
        radial_length = (
            graph.edge_length
            if pairs is None
            else graph.edge_length[pairs.representatives]
        )
        pair_basis, pair_cutoff = self.radial_basis(
            radial_length, node_type, radial_index, self.atomic_numbers
        )
        edge_cutoff = (
            pair_cutoff
            if pairs is None or pair_cutoff is None
            else pairs.expand(pair_cutoff)
        )
        message_cutoff = None
        if hasattr(self, "degree_cutoffs"):
            message_cutoff = self.radial_basis.cutoff_fn(
                radial_length, self.degree_cutoffs.to(radial_length)
            )
            if pairs is not None:
                message_cutoff = pairs.expand(message_cutoff)
        if self.use_cutoff_scatter_norm:
            message_cutoff = CutoffScatterNorm.edge_weights(
                edge_cutoff if message_cutoff is None else message_cutoff,
                data["edge_index"][1],
                graph.lmp_natoms[0]
                if graph.lmp_data is not None
                else node_type.size(0),
            )
        if message_cutoff is not None:
            message_cutoff = message_cutoff.to(self.model_dtype)

        # === angular basis ===
        edge_wigner, edge_wigner_inv = self._spatial_frames(data, graph)
        edge_attrs = (
            self.o3_angular_basis(
                graph.edge_vector / graph.edge_length.clamp_min(1e-12)
            )
            if getattr(self, "use_o3_angular_basis", True)
            else graph.edge_vector.new_empty((graph.edge_vector.size(0), 0))
        )
        cartesian_edge_attrs = (
            self.co3_angular_basis(
                graph.edge_vector / graph.edge_length.clamp_min(1e-12)
            )
            if getattr(self, "co3_angular_basis", None) is not None
            and not all(
                interaction.use_eqx
                for interaction in self.interactions
                if isinstance(interaction, O3IctdInteraction)
            )
            else None
        )

        pair_basis = pair_basis.to(self.model_dtype)
        edge_radial_basis = pair_basis if pairs is None else pairs.expand(pair_basis)
        edge_attrs = edge_attrs.to(self.model_dtype)
        if edge_cutoff is not None:
            edge_cutoff = edge_cutoff.to(self.model_dtype)
        if self.attenuation is not None:
            factor = self.attenuation(
                radial_length, node_type, radial_index, self.atomic_numbers
            ).to(self.model_dtype)
            if pairs is not None:
                factor = pairs.expand(factor)
            scale = edge_cutoff if message_cutoff is None else message_cutoff
            message_cutoff = factor if scale is None else scale * factor
        if cartesian_edge_attrs is not None:
            cartesian_edge_attrs = cartesian_edge_attrs.to(self.model_dtype)
        if isinstance(edge_wigner, dict):
            edge_wigner = {
                key: value.to(self.model_dtype) for key, value in edge_wigner.items()
            }
            edge_wigner_inv = {
                key: value.to(self.model_dtype)
                for key, value in edge_wigner_inv.items()
            }
        elif edge_wigner is not None:
            shared_rotation = edge_wigner_inv is edge_wigner
            edge_wigner = edge_wigner.to(self.model_dtype)
            edge_wigner_inv = (
                edge_wigner if shared_rotation else edge_wigner_inv.to(self.model_dtype)
            )

        initial_noncollinear_magmoms = data.get("initial_noncollinear_magmoms")
        magnetic_radial_basis = None
        magnetic_node_info = None
        magnetic_node_attrs = None
        magnetic_edge_attrs = None
        if self.use_magnetic_interaction:
            if initial_noncollinear_magmoms is None:
                raise ValueError(
                    "A magnetic model requires initial_noncollinear_magmoms"
                )
            (
                magnetic_radial_basis,
                magnetic_node_attrs,
                magnetic_edge_attrs,
            ) = self.magnetic_basis(
                initial_noncollinear_magmoms,
                node_type,
                data["edge_index"],
                node_fidelity=(
                    graph.node_fidelity[:1] if graph.lmp else graph.node_fidelity
                ),
                compute_edge=getattr(self, "use_magnetic_edge_attrs", True),
            )
            magnetic_radial_basis = magnetic_radial_basis.to(self.model_dtype)
            magnetic_node_info = (magnetic_radial_basis, magnetic_radial_basis)
            magnetic_node_attrs = magnetic_node_attrs.to(self.model_dtype)
            if magnetic_edge_attrs is not None:
                magnetic_edge_attrs = magnetic_edge_attrs.to(self.model_dtype)

        # === node initialize ===
        node_feats = self.node_embedding(node_type)
        initial_feats = node_feats
        if hasattr(self, "uie_embedding"):
            uie_feats = self.uie_embedding(data)
            node_feats = node_feats + uie_feats
        else:
            uie_feats = None

        edge_feats = self.edge_embedding(
            node_feats,
            node_type,
            pair_basis,
            radial_index,
            None if pair_cutoff is None else pair_cutoff.to(self.model_dtype),
        )
        directed_elements = isinstance(self.edge_embedding, Element2EdgeEmbedding)
        endpoint_types = (
            node_type[data["edge_index"] if directed_elements else radial_index]
            if isinstance(self.edge_embedding, ElementEdgeEmbedding)
            else None
        )
        indexed_types = None
        if (
            endpoint_types is not None
            and not directed_elements
            and self.first_indexed_layer is not None
            and self.interactions[self.first_indexed_layer].use_eqx
        ):
            indexed_types = indexed_rows(
                endpoint_types,
                self.num_elements,
                dtype=edge_feats.dtype,
                reduce="mean",
                backend=self.interactions[
                    self.first_indexed_layer
                ].rejector.eqx_tp.backend,
            )

        forces_embedding = None
        noise_mask_tensor = None
        dens_batch_mask_tensor = None
        if self.training and self.use_dens:
            forces_embedding, noise_mask_tensor, dens_batch_mask_tensor = (
                self._forward_dens_forces_encoding(data)
            )

        # === representation Learning ===
        shells = None
        if hasattr(self, "degree_cutoffs") and any(
            hasattr(inter.rejector, "outer_shells") and inter.use_eqx
            for inter in self.interactions
        ):
            shells = interaction_shells(
                radial_length,
                self.degree_cutoffs,
                self.shell_caps,
                data["edge_index"],
                edge_attrs,
                message_cutoff,
                pairs,
            )
        if self.use_luna:
            conv = self.interactions[0].rejector.fused_tp
            scale = edge_cutoff if message_cutoff is None else message_cutoff
            if scale is not None:
                if hasattr(self, "degree_cutoffs"):
                    scale = scale.index_select(1, self.harmonic_degrees)
                edge_attrs = edge_attrs * scale
            luna_graph = conv.prepare_graph(
                data["edge_index"], node_type.size(0), edge_attrs, pairs
            )
        prev_feats = []
        extra = {}
        if hasattr(self, "nemora"):
            from ..multipole_tree import multipole_tree

            tree = multipole_tree(
                data["positions"],
                data["batch"],
                graph.lattice,
                data.get("pbc"),
                next(iter(self.nemora.values())).cutoff,
                data,
            )
        for idx, (edge_update, inter, prod) in enumerate(
            zip(self.edge_updates, self.interactions, self.products)
        ):
            node_types = node_type
            local_node_type = node_type
            this_edge_feats = edge_update(
                node_feats,
                node_types,
                edge_feats,
                data["edge_index"],
                edge_cutoff,
            )
            if graph.lmp and idx > 0:
                local_node_type = node_type_local
            interaction_inputs = {}
            if self.use_luna:
                interaction_inputs["luna_graph"] = luna_graph
            if shells and hasattr(inter.rejector, "outer_shells"):
                interaction_inputs["shells"] = shells
            if pairs is not None:
                interaction_inputs["edge_pairs"] = pairs
            if isinstance(inter, O3MagneticWigner6jInteraction):
                interaction_inputs["magnetic_node_attrs"] = magnetic_node_attrs
            if isinstance(self.edge_embedding, ElementEdgeEmbedding):
                interaction_inputs["element"] = (
                    self.edge_embedding.layer_weights(idx),
                    indexed_types
                    if indexed_types is not None and self.indexed_element_layers[idx]
                    else endpoint_types,
                )
            node_feats, sc = inter(
                node_feats,
                node_types,
                local_node_type,
                edge_radial_basis,
                this_edge_feats,
                cartesian_edge_attrs
                if isinstance(inter, O3IctdInteraction)
                else edge_attrs,
                data["edge_index"],
                edge_cutoff,
                edge_wigner,
                edge_wigner_inv,
                magnetic_node_info,
                magnetic_edge_attrs,
                data["batch"],
                graph,
                message_cutoff=message_cutoff,
                **interaction_inputs,
            )
            if graph.lmp and idx == 0:
                local_node_type = node_type_local
            if self.uee_embeddings is not None:
                node_feats = self.uee_embeddings[idx](node_feats, local_node_type, data)
            if forces_embedding is not None and idx == 0:
                node_feats = node_feats + forces_embedding
            node_feats = prod(
                node_feats,
                local_node_type,
                sc,
                data["batch"],
            )
            if hasattr(self, "nemora") and str(idx) in self.nemora:
                update, energy = self.nemora[str(idx)](node_feats, tree, initial_feats)
                node_feats = node_feats + update
                selected = energy[graph.num_atoms_arange, graph.node_fidelity].double()
                extra["nemora_energy"] = extra.get("nemora_energy", 0) + selected
            if idx == self.num_layers - 1 and hasattr(self, "final_norm"):
                node_feats = self.final_norm(node_feats)
            prev_feats.append(node_feats)

        return {
            "descriptors": prev_feats,
            **extra,
            # "edge_descriptors": edge_descriptors,
            "uie_feats": uie_feats,
            "noise_mask_tensor": noise_mask_tensor,
            "dens_batch_mask_tensor": dens_batch_mask_tensor,
            "magnetic_radial_basis": magnetic_radial_basis,
        }

    def _generate_dens_data(self, data: Dict[str, torch.Tensor]):
        num_atoms = data["node_type"].size(0)
        num_graphs = len(data["ptr"]) - 1
        device = data["node_type"].device

        if "direct_forces" in data:
            forces_data = data["direct_forces"]
        else:
            forces_data = data["forces"]
        if "noise_mask" in data:
            noise_mask = data["noise_mask"].view(-1, 1)
        else:
            noise_mask = torch.ones((num_atoms, 1), dtype=torch.bool, device=device)
        if "dens_batch_mask" in data:
            dens_batch_mask = data["dens_batch_mask"].view(-1, 1)
        else:
            dens_batch_mask = torch.ones(
                (num_graphs, 1), dtype=torch.bool, device=device
            )

        forces_sh = spherical_harmonics(
            l=self.irreps_forces_sh,
            x=forces_data,
            backend=eqx_backend("conv"),
            normalize=True,
            normalization="component",
        )

        return forces_data, forces_sh, noise_mask, dens_batch_mask

    def _forward_dens_forces_encoding(self, data):
        forces_data, forces_sh, noise_mask, dens_batch_mask = self._generate_dens_data(
            data
        )
        forces_norm = forces_data.norm(dim=-1, keepdim=True)
        forces_norm = forces_norm / math.sqrt(3.0)
        forces_embedding = forces_sh * forces_norm  # [node, 3]
        forces_embedding = self.forces_embedding(forces_embedding.to(self.model_dtype))
        forces_embedding = forces_embedding * noise_mask
        return forces_embedding, noise_mask, dens_batch_mask

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        for angular_basis in ("so2_angular_basis", "o2_angular_basis"):
            state_dict.pop(
                f"{prefix}{angular_basis}.wigner_index_to_m_array",
                None,
            )
            state_dict.pop(
                f"{prefix}{angular_basis}.wigner_inv_rescale",
                None,
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class PairRepresentation(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps | str,
        irreps_sh: o3.Irreps | str,
        irreps_out: o3.Irreps | str,
        num_channel: int,
        atomic_numbers: list[int],
        cutoff: float,
        radial_basis: dict,
        interaction_type: str = "cgtp",
        mlp_type: str = "mlp_v1",
        covalent_radii: dict | None = None,
        attenuation: Attenuation | None = None,
    ) -> None:
        super().__init__()
        self.num_layers = 1
        if cutoff <= 0:
            raise ValueError("Edge cutoff must be positive.")
        self.cutoff = float(cutoff)
        self.irreps_in = o3.Irreps(irreps_in)
        self.atomic_numbers = list(atomic_numbers)
        self.radial_basis = RadialBasis(
            cutoff=cutoff,
            atomic_numbers=atomic_numbers,
            num_basis=radial_basis["num_radial_basis"],
            cutoff_fn=radial_basis["cutoff_fn"],
            polynomial_cutoff=radial_basis["polynomial_cutoff"],
            radial_basis=radial_basis["radial_basis"],
            distance_transform=radial_basis["distance_transform"],
            trainable=radial_basis["trainable"],
            apply_cutoff=False,
            gaussian_width=radial_basis["gaussian_width"],
            lmax=o3.Irreps(irreps_sh).lmax,
            max_eigenvalue=radial_basis["max_eigenvalue"],
            use_interpolation=radial_basis["use_interpolation"],
            covalent_radii=covalent_radii,
        )
        self.attenuation = attenuation
        if self.attenuation is not None and interaction_type != "cgtp":
            raise ValueError("Attenuation requires a cgtp pair interaction.")
        if self.radial_basis.widths is not None and interaction_type != "cgtp":
            raise ValueError(
                f"{radial_basis['radial_basis']} requires a cgtp pair interaction."
            )
        if interaction_type not in EDGE_INTERACTION:
            raise ValueError("interaction_type must be 'cgtp' or 'o2'.")
        self.interactions = torch.nn.ModuleList()
        edge_irreps = self.irreps_in
        for _ in range(self.num_layers):
            interaction = EDGE_INTERACTION[interaction_type](
                edge_irreps,
                irreps_sh,
                irreps_out,
                num_channel,
                len(atomic_numbers),
                dict(
                    radial_basis,
                    num_radial_basis=self.radial_basis.num_basis,
                    widths=self.radial_basis.widths,
                ),
                mlp_type=mlp_type,
            )
            self.interactions.append(interaction)
            edge_irreps = interaction.irreps_out
        self.irreps_out = edge_irreps
        self.o3_angular_basis = None
        self.o2_angular_basis = None
        if interaction_type == "cgtp":
            self.o3_angular_basis = SphericalHarmonics(
                irreps_sh,
                normalize=True,
                normalization="component",
                backend=eqx_backend("conv"),
            )
        else:
            lmax = max(self.irreps_in.lmax, self.irreps_out.lmax)
            self.o2_angular_basis = o2.WignerD(
                lmax,
                lmax,
                method="auto"
                if acceleration_enabled("eqx", kernel="conv")
                else "recursive",
                backend=eqx_backend("conv"),
            )
        for angular_basis in (self.o2_angular_basis, self.o3_angular_basis):
            if angular_basis is not None:
                angular_basis.geometry_precision = True

    def forward(
        self,
        node_feats: torch.Tensor,
        node_type: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        edge_shifts: torch.Tensor,
        lattice: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        model_dtype = node_feats.dtype
        positions = positions.to(torch.float64)
        lattice = lattice.to(torch.float64)
        source, target = edge_index
        edge_vector = (
            positions[target]
            - positions[source]
            + torch.einsum(
                "ei,eij->ej", edge_shifts.to(lattice.dtype), lattice[batch[source]]
            )
        )
        edge_length = torch.linalg.vector_norm(edge_vector, dim=-1, keepdim=True)
        atomic_numbers = torch.tensor(
            self.atomic_numbers, dtype=torch.int64, device=edge_vector.device
        )
        edge_radial_basis, edge_cutoff = self.radial_basis(
            edge_length, node_type, edge_index, atomic_numbers
        )
        edge_attrs = (
            self.o3_angular_basis(edge_vector)
            if self.o3_angular_basis is not None
            else None
        )
        edge_wigner = (
            self.o2_angular_basis.forward_packed(edge_vector)
            if self.o2_angular_basis is not None
            else None
        )
        edge_radial_basis = edge_radial_basis.to(model_dtype)
        if edge_attrs is not None:
            edge_attrs = edge_attrs.to(model_dtype)
        if edge_wigner is not None:
            edge_wigner = edge_wigner.to(model_dtype)
        edge_cutoff = edge_cutoff.to(model_dtype)
        if self.attenuation is not None:
            edge_cutoff = edge_cutoff * self.attenuation(
                edge_length, node_type, edge_index, atomic_numbers
            ).to(model_dtype)
        return self.interactions[0](
            node_feats,
            edge_index,
            edge_radial_basis,
            edge_attrs,
            edge_cutoff,
            edge_wigner,
            node_type,
            **(
                {"edge_length": edge_length}
                if hasattr(self.interactions[0], "conv_weights")
                else {}
            ),
        )
