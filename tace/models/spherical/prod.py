################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from collections.abc import Mapping, Sequence

import torch
from e3nn import o3

from equivariantx.o3 import (
    ContractionInstruction,
    GeneralizedContraction,
    TransposeIrrepsLayout,
    UuuFullyConnectedSymmetricContraction,
)
from equivariantx.ops import config as eqx_config
from tace.utils.env import acceleration_enabled, eqx_backend

from ..linear import e3nnElementLinear, e3nnLinear, has_lora, torchLinear
from ..mlp import ACTIVATION
from .base import Product
from .dropout import GraphDropPath
from .fused import UuuSymmetricContraction, UuuTensorProduct
from .paths import SymmetricProductPaths


class PathProduct(Product):
    def __init__(
        self, *args, instructions=None, use_reduced_path: bool = False, **kwargs
    ):
        if use_reduced_path and instructions is not None:
            raise ValueError("use_reduced_path cannot be combined with instructions.")
        self.use_reduced_path = use_reduced_path
        self.instructions = (
            None
            if instructions is None
            else tuple(
                tuple(ContractionInstruction(i, j, o3.Irrep(ir)) for i, j, ir in order)
                for order in instructions
            )
        )
        self.use_generalized_cg = bool(self.use_generalized_cg)
        super().__init__(*args, **kwargs)

    def validate_instructions(self):
        if self.instructions is None:
            return
        if len(self.instructions) != self.correlation - 1:
            raise ValueError(
                "Provide one instruction list per correlation order starting at two."
            )
        for d, (paths, targets) in enumerate(
            zip(self.instructions, self.irreps_tp_out_list), 2
        ):
            allowed = {ir for _, ir in targets}
            if any(ir not in allowed for _, _, ir in paths):
                raise ValueError(
                    f"Instruction output is not an allowed degree-{d} target."
                )

    @property
    def product_stages(self):
        """Distinct binary products in the value and gate branches."""
        return (*self.aces, *getattr(self, "gate_aces", ()))

    def build_generalized(self, shared, irreps=None):
        orders = [
            [(i, j, tp.irreps_out[k].ir) for i, j, k, _, _ in tp.instructions]
            for tp in self.aces
        ]
        return GeneralizedContraction(
            self.irreps_hidden if irreps is None else irreps,
            orders,
            shared_inputs=shared,
            backend=eqx_backend("product"),
        )


class CgtpACE(PathProduct):
    """Channel-wise ACE with element-dependent or element-independent coefficients.

    Parameters
    ----------
    instructions : sequence of sequences, optional
        Ordered coupling paths for degrees two and above.
    **kwargs
        Parameters of :class:`~tace.models.spherical.base.Product`.
    use_reduced_path : bool, optional
        Keep a linearly independent basis of repeated-input CG paths at each
        order. Defaults to False.
    """

    use_generalized_cg = False

    def _setup(self):
        self.validate_instructions()
        self.use_eqx = acceleration_enabled("eqx", kernel="product")
        for_coefs = {
            "irreps_out": self.irreps_coefs_out,
            "bias": self.use_bias,
        }
        coefs_cls = e3nnLinear if self.agnostic else e3nnElementLinear
        if not self.agnostic:
            for_coefs["num_elements"] = self.num_elements

        self.aces = torch.nn.ModuleList()
        self.coefs = torch.nn.ModuleList()
        self.coefs.append(
            coefs_cls(
                o3.Irreps(
                    [(self.num_hidden_channel, ir) for _, ir in self.irreps_hidden]
                ).simplify(),
                **for_coefs,
            )
        )
        self.irreps_base = self.irreps_hidden
        product_in1 = self.irreps_hidden
        symmetric_paths = (
            SymmetricProductPaths(product_in1, use_reduced_path=self.use_reduced_path)
            if self.correlation > 2 or self.use_reduced_path
            else None
        )
        for nu in range(2, self.correlation + 1):
            ace = UuuTensorProduct(
                irreps_in1=product_in1,
                irreps_in2=self.irreps_base,
                irreps_out=self.irreps_tp_out_list[nu - 2],
                l1l2=self.l1l2,
                trainable=False,
                identical_inputs=nu == 2,
                symmetric_paths=symmetric_paths,
                instructions=None
                if self.instructions is None
                else self.instructions[nu - 2],
            )
            self.aces.append(ace)
            self.coefs.append(
                coefs_cls(
                    o3.Irreps(
                        [(self.num_hidden_channel, ir) for _, ir in ace.irreps_out]
                    ).simplify(),
                    **for_coefs,
                )
            )
            product_in1 = ace.irreps_out

        if self.use_generalized_cg:
            self.generalized = self.build_generalized(True)
        if self.use_eqx and self.aces:
            self.eqx_ace = UuuFullyConnectedSymmetricContraction(
                [ace.tp for ace in self.aces],
                [coef.linear for coef in self.coefs],
            )

        self.linear_up = (
            e3nnLinear(self.irreps_in, self.irreps_hidden, bias=self.use_bias)
            if self.project_input
            else torch.nn.Identity()
        )
        self.linear = e3nnLinear(
            o3.Irreps(
                [(self.num_hidden_channel, ir) for _, ir in self.irreps_coefs_out]
            ),
            self.irreps_out,
            bias=self.use_bias,
        )
        if (self.layer > 0 or self.use_first_dropout) and self.stochastic_depth_p > 0.0:
            self.stochastic_depth = GraphDropPath(self.stochastic_depth_p)

    def forward(
        self,
        node_feats: torch.Tensor,
        node_type: torch.Tensor,
        sc: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if self.agnostic:
            for_coefs = {}
        else:
            for_coefs = {"node_type": node_type}

        node_feats = self.linear_up(node_feats)
        corr_feats = node_feats
        if (
            hasattr(self, "eqx_ace")
            and (
                not self.use_generalized_cg
                or (self.eqx_ace.backend == "cuda" and node_feats.is_cuda)
            )
            and not any(has_lora(coef) for coef in self.coefs)
        ):
            weights = []
            for coef in self.coefs:
                if coef.use_matrix_weight:
                    rows = 1 if self.agnostic else self.num_elements
                    weight = torch.cat(
                        [w.reshape(rows, -1) for w in coef.weight], dim=-1
                    )
                else:
                    weight = coef.weight.reshape(
                        1 if self.agnostic else self.num_elements, -1
                    )
                weights.append(weight)
            types = (
                torch.zeros(
                    node_feats.shape[0], dtype=torch.long, device=node_feats.device
                )
                if self.agnostic
                else node_type
            )
            if self.use_generalized_cg and len(self.aces) > 1:
                prefix = self.generalized(node_feats, max_degree=self.correlation - 1)[
                    1:
                ]
                outs = self.eqx_ace(node_feats, weights, types, prefix=prefix)
            else:
                outs = self.eqx_ace(node_feats, weights, types)
            for coef in self.coefs:
                if coef.bias is not None:
                    bias = (
                        coef.bias
                        if self.agnostic
                        else coef.bias.reshape(self.num_elements, -1)[node_type]
                    )
                    outs = (
                        outs + bias.index_select(-1, coef._bias_index) * coef._bias_mask
                    )
        elif self.use_generalized_cg:
            features = self.generalized(node_feats)
            outs = self.coefs[0](features[0], **for_coefs)
            for i, coef in enumerate(self.coefs[1:], 1):
                outs = outs + coef(features[i], **for_coefs)
        else:
            outs = self.coefs[0](corr_feats, **for_coefs)
            for index, ace in enumerate(self.aces):
                corr_feats = ace(corr_feats, node_feats)
                outs = outs + self.coefs[index + 1](corr_feats, **for_coefs)

        outs = self.linear(outs)
        if hasattr(self, "stochastic_depth"):
            outs = self.stochastic_depth(outs, batch)
        if sc is not None:
            outs = sc + outs
        return outs


class SymmetricContraction(Product):
    """Channel-wise symmetric contraction with optional input projection.

    Parameters
    ----------
    **kwargs
        Parameters of :class:`~tace.models.spherical.base.Product`. ``correlation``
        selects the maximum polynomial degree. ``num_channel`` sets the width.
        ``agnostic=True`` shares contraction coefficients across elements.
        ``l1l2`` must be ``None``; explicit path selection is not supported.

    Notes
    -----
    The contraction backend follows ``TACE_USE_EQX`` and ``TACE_USE_CUE``,
    in that priority order.
    Bilinear gates are not supported.

    Examples
    --------
    >>> PRODUCT["symmetric_contraction"] is SymmetricContraction
    True
    """

    def _setup(self):
        from .symmetric_contraction import U_matrix_real

        if self.l1l2 is not None:
            raise NotImplementedError(
                "symmetric_contraction does not support explicit path selection. "
                "Set product_basis.l1l2 to null."
            )
        if self.correlation < 1:
            raise ValueError("symmetric_contraction requires a positive correlation.")
        if self.nonlinear is not None:
            raise ValueError("symmetric_contraction requires nonlinear=None.")

        self.linear_up = (
            e3nnLinear(self.irreps_in, self.irreps_hidden, bias=self.use_bias)
            if self.project_input
            else torch.nn.Identity()
        )
        self.reshape = TransposeIrrepsLayout(
            self.irreps_hidden,
            source="mul_ir",
            target="mul_ir",
            flat_out=False,
            backend=eqx_backend("product"),
        )
        coupling_irreps = o3.Irreps([(1, ir) for _, ir in self.irreps_hidden])
        tensors, weights = [], []
        num_elements = 1 if self.agnostic else self.num_elements
        for output, (_, ir) in enumerate(self.irreps_coefs_out):
            for degree in range(self.correlation, 0, -1):
                tensor = U_matrix_real(
                    coupling_irreps,
                    o3.Irreps([(1, ir)]),
                    degree,
                    dtype=torch.float64,
                    use_cueq_cg=False,
                )[-1]
                if not tensor.any():
                    continue
                num_paths = tensor.shape[-1]
                tensors.append((output, degree, tensor))
                weights.append(
                    torch.randn(num_elements, num_paths, self.num_hidden_channel)
                    / num_paths
                )
        self.product = UuuSymmetricContraction(
            self.irreps_hidden,
            self.irreps_coefs_out,
            tensors,
        )
        self.weight = torch.nn.Parameter(
            torch.cat(weights, dim=1)
            if weights
            else torch.empty(num_elements, 0, self.num_hidden_channel)
        )
        self.linear = e3nnLinear(
            self.irreps_coefs_out, self.irreps_out, bias=self.use_bias
        )
        if (self.layer > 0 or self.use_first_dropout) and self.stochastic_depth_p > 0.0:
            self.stochastic_depth = GraphDropPath(self.stochastic_depth_p)

    def forward(
        self,
        node_feats: torch.Tensor,
        node_type: torch.Tensor,
        sc: torch.Tensor | None,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if self.agnostic:
            node_type = torch.zeros(
                node_feats.shape[0], dtype=torch.long, device=node_feats.device
            )
        features = self.reshape(self.linear_up(node_feats))
        output = self.linear(self.product(features, self.weight, node_type))
        if hasattr(self, "stochastic_depth"):
            output = self.stochastic_depth(output, batch)
        if sc is not None:
            output = sc + output
        return output


class AsymmetricContraction(PathProduct):
    """Contract independent CG factors with path and channel gates from a second chain.

    Parameters
    ----------
    **kwargs
        Parameters of :class:`~tace.models.spherical.base.Product`.
    num_gate_channel : int, optional
        Multiplicity of each gate input irrep. Defaults to the product hidden width.
    instructions : sequence of sequences, optional
        Ordered coupling paths for degrees two and above.
    use_reduced_path : bool, optional
        Apply the repeated-input CGTP path selection. Defaults to False.
        This restricts independent nonlinear factors; it is not an equivalent
        reparameterization of the unreduced model.

    Examples
    --------
    >>> PRODUCT["asymmetric_contraction"] is AsymmetricContraction
    True
    """

    asymmetric = True
    use_generalized_cg = False
    _compiled_cg_rows = True

    def __init__(self, *args, num_gate_channel: int | None = None, **kwargs):
        self.num_gate_channel = num_gate_channel
        super().__init__(*args, **kwargs)

    def _setup(self) -> None:
        self.validate_instructions()
        self.asymmetric = bool(self.asymmetric)
        if self.correlation < 1:
            raise ValueError("Nonlinear products require a positive correlation.")
        if self.nonlinear is not None:
            raise ValueError("Nonlinear products require nonlinear=None.")
        if not any(ir.is_scalar() for _, ir in self.irreps_in):
            raise ValueError("Nonlinear products require invariant scalar inputs.")

        if self.num_gate_channel is None:
            self.num_gate_channel = self.num_hidden_channel
        self.irreps_gate = o3.Irreps(
            [(self.num_gate_channel, ir) for _, ir in self.irreps_hidden]
        )
        self.num_inputs = 2 * (self.correlation if self.asymmetric else 1)
        self.aces = torch.nn.ModuleList()
        self.gate_aces = (
            torch.nn.ModuleList()
            if self.num_gate_channel != self.num_hidden_channel
            else ()
        )
        self.coefs = torch.nn.ModuleList()
        irreps = self.irreps_hidden
        paths = SymmetricProductPaths(irreps, use_reduced_path=self.use_reduced_path)
        self.gate_slices = []
        self.weight_numel = 0
        for degree in range(1, self.correlation + 1):
            if degree > 1:
                product = UuuTensorProduct(
                    irreps,
                    self.irreps_hidden,
                    self.irreps_tp_out_list[degree - 2],
                    l1l2=self.l1l2,
                    symmetric_paths=paths,
                    instructions=None
                    if self.instructions is None
                    else self.instructions[degree - 2],
                )
                self.aces.append(product)
                irreps = product.irreps_out
                if self.num_gate_channel != self.num_hidden_channel:
                    self.gate_aces.append(
                        UuuTensorProduct(
                            self.gate_aces[-1].irreps_out
                            if self.gate_aces
                            else self.irreps_gate,
                            self.irreps_gate,
                            self.irreps_tp_out_list[degree - 2],
                            instructions=[
                                (i, j, irreps[k].ir)
                                for i, j, k, _, _ in product.instructions
                            ],
                        )
                    )
            self.coefs.append(
                e3nnLinear(irreps.simplify(), self.irreps_coefs_out, bias=self.use_bias)
            )
            offset = sum(mul for mul, _ in irreps)
            self.gate_slices.append((self.weight_numel, self.weight_numel + offset))
            self.weight_numel += offset

        irreps_up = self._set_product_indices()
        self.linear_up = e3nnLinear(
            self.irreps_in.simplify(), irreps_up, bias=self.use_bias
        )
        self.gate = torch.nn.Sequential(
            torchLinear(
                sum(
                    getattr(self, f"scalar_index_{d}").numel()
                    for d in range(1, self.correlation + 1)
                ),
                self.weight_numel,
                bias=self.use_bias,
            ),
            ACTIVATION["scaled_silu"](),
        )
        self.linear = e3nnLinear(
            self.irreps_coefs_out, self.irreps_out, bias=self.use_bias
        )
        if (self.layer > 0 or self.use_first_dropout) and self.stochastic_depth_p > 0.0:
            self.stochastic_depth = GraphDropPath(self.stochastic_depth_p)
        if self.use_generalized_cg:
            self.generalized = self.build_generalized(not self.asymmetric)
            if self.num_gate_channel != self.num_hidden_channel:
                self.gate_generalized = self.build_generalized(
                    not self.asymmetric, self.irreps_gate
                )
        self._configure_eqx()

    def _set_product_indices(self, device=None):
        self.factor_dim = self.irreps_hidden.dim
        count = self.num_inputs // 2
        self.factor_dims = (self.factor_dim,) * count + (self.irreps_gate.dim,) * count
        factors = type(self.irreps_hidden)(
            list(self.irreps_hidden) * count + list(self.irreps_gate) * count
        )
        slices = factors.slices()
        sorted_factors = factors.sort()
        order = torch.cat(
            [
                torch.arange(slices[i].start, slices[i].stop, device=device)
                for i in sorted_factors.inv
            ]
        )
        self.register_buffer("factor_index", order.argsort(), persistent=False)
        for degree, irreps in enumerate(
            (self.irreps_hidden, *(tp.irreps_out for tp in self.aces)), 1
        ):
            gates, scalars, offset, gate_offset = [], [], 0, 0
            for mul, ir in irreps:
                gates.extend(
                    i for i in range(offset, offset + mul) for _ in range(ir.dim)
                )
                if ir.is_scalar():
                    scalars.extend(
                        range(gate_offset, gate_offset + self.num_gate_channel)
                    )
                gate_offset += self.num_gate_channel * ir.dim
                offset += mul
            for name, indices in (("gate", gates), ("scalar", scalars)):
                self.register_buffer(
                    f"{name}_index_{degree}",
                    torch.tensor(indices, dtype=torch.long, device=device),
                    persistent=False,
                )
        return sorted_factors.irreps.simplify()

    def _configure_eqx(self) -> None:
        """Prepare the optional fusion only if selected for this representation."""
        if acceleration_enabled("eqx", kernel="product") and (
            not self.use_generalized_cg or self.generalized.codegen_supported
        ):
            self.build_eqx()
        else:
            self._clear_eqx()

    def _clear_eqx(self):
        for name in ("eqx_metadata", "eqx_bindings", "eqx_products"):
            if hasattr(self, name):
                delattr(self, name)

    def build_eqx(self) -> None:
        """Build the fused product from its operators and parameters."""
        from equivariantx_foundation.models.tace.nonlinear_ace import (
            build,
            build_product,
        )

        self.eqx_metadata, self.eqx_bindings = build(self)
        if not self.use_generalized_cg:
            self.eqx_products = tuple(
                (build_product(product.tp), product.irreps_out.dim)
                for product in self.product_stages
            )

    def forward(
        self,
        node_feats: torch.Tensor,
        node_type: torch.Tensor,
        sc: torch.Tensor | None,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if (
            hasattr(self, "eqx_metadata")
            and node_feats.is_cuda
            and eqx_config.DEFAULT_BACKEND == "cuda"
            and node_feats.dtype in (torch.float32, torch.float64)
            and acceleration_enabled("eqx", kernel="product")
            # Inductor reuses the native factors across force derivatives.
            and not (self.training and acceleration_enabled("compile"))
            and not any(
                has_lora(layer)
                for layer in (self.linear_up, self.gate[0], *self.coefs, self.linear)
            )
        ):
            from equivariantx_foundation.models.tace.nonlinear_ace import run

            output = run(self, node_feats)
        else:
            projected = self.linear_up(node_feats).index_select(-1, self.factor_index)
            factors = projected.split(self.factor_dims, dim=-1)
            split = self.num_inputs // 2
            values = self._product_orders(factors[:split])
            invariants = self._product_orders(factors[split:], gate=True)
            weight = self.gate(
                torch.cat(
                    [
                        value.index_select(-1, getattr(self, f"scalar_index_{degree}"))
                        for degree, value in enumerate(invariants, 1)
                    ],
                    dim=-1,
                )
            )
            output = None
            for degree, (value, linear, (start, stop)) in enumerate(
                zip(values, self.coefs, self.gate_slices), 1
            ):
                gate = weight[:, start:stop].index_select(
                    -1, getattr(self, f"gate_index_{degree}")
                )
                term = linear(value * gate)
                output = term if output is None else output + term
            output = self.linear(output)
        if hasattr(self, "stochastic_depth"):
            output = self.stochastic_depth(output, batch)
        if sc is not None:
            output = sc + output
        return output

    def _product_orders(self, factors, gate=False):
        separate = gate and self.num_gate_channel != self.num_hidden_channel
        if self.use_generalized_cg:
            return (self.gate_generalized if separate else self.generalized)(*factors)
        fused = (
            self._compiled_cg_rows
            and hasattr(self, "eqx_products")
            and factors[0].is_cuda
            and factors[0].dtype in (torch.float32, torch.float64)
            and self.training
            and acceleration_enabled("eqx", kernel="product")
            and acceleration_enabled("compile")
        )
        values = [factors[0]]
        for i, product in enumerate(self.gate_aces if separate else self.aces):
            right = factors[i + 1 if self.asymmetric else 0]
            if fused:
                from equivariantx.ops.common.channel_product import channel_product

                metadata, dim = self.eqx_products[len(self.aces) + i if separate else i]
                value = channel_product(
                    metadata,
                    repr((((0, 1, 2), 2, 0, 0),)),
                    [values[-1], right, right.new_empty((0, dim))],
                )[0]
            else:
                value = product(values[-1], right)
            values.append(value)
        return values


PRODUCT: dict[str, type[Product]] = {
    "cgtp": CgtpACE,
    "symmetric_contraction": SymmetricContraction,
    "asymmetric_contraction": AsymmetricContraction,
}

PRODUCT_ALIASES = {
    "coupled": "cgtp",
    "mace": "symmetric_contraction",
    "tace": "asymmetric_contraction",
    "nl_cgtp": "asymmetric_contraction",
}

PRODUCT.update({alias: PRODUCT[target] for alias, target in PRODUCT_ALIASES.items()})


def resolve_product_type(
    value: str | Sequence[str], aliases: Mapping[str, str] = PRODUCT_ALIASES
) -> str | list[str]:
    """Resolve product aliases without changing layer order.

    Parameters
    ----------
    value : str or sequence of str
        One product name or one name per layer.
    aliases : mapping of str to str, optional
        Name replacements. Defaults to the spherical product aliases.

    Returns
    -------
    str or list of str
        Resolved names. Unmapped names are unchanged.

    Examples
    --------
    >>> resolve_product_type(["mace", "tace"])
    ['symmetric_contraction', 'asymmetric_contraction']
    """
    if isinstance(value, str):
        return aliases.get(value, value)
    return [aliases.get(name, name) for name in value]
