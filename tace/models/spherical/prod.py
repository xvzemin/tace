################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from collections.abc import Mapping, Sequence

import torch
from e3nn import o3

from equivariantx.nn.linear import flat_weights
from equivariantx.o3 import (
    ContractionInstruction,
    GauntTensorProduct,
    GeneralizedContraction,
    MatrixTensorProduct,
    TransposeIrrepsLayout,
    UuuFullyConnectedSymmetricContraction,
)
from equivariantx.o3.generalized import HornerContraction
from equivariantx.ops import config as eqx_config
from tace.utils.env import acceleration_enabled, eqx_backend

from ..linear import e3nnElementLinear, e3nnLinear, has_lora, linear_weights
from ..mlp import ACTIVATION
from .base import Product
from .fused import UuuSymmetricContraction, UuuTensorProduct
from .paths import SymmetricProductPaths


def _group_projection(irreps, device=None):
    grouped = irreps.sort()
    slices = irreps.slices()
    order = torch.cat(
        [
            torch.arange(slices[i].start, slices[i].stop, device=device)
            for i in grouped.inv
        ]
    )
    return grouped.irreps.simplify(), order.argsort()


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

    def build_generalized(self, shared):
        orders = [
            [(i, j, tp.irreps_out[k].ir) for i, j, k, _, _ in tp.instructions]
            for tp in self.aces
        ]
        return GeneralizedContraction(
            self.irreps_hidden,
            orders,
            shared_inputs=shared,
            backend=eqx_backend("product"),
        )


class SymmetricContraction(Product):
    """Contract repeated projected features with one coefficient per path and channel.

    Parameters
    ----------
    **kwargs
        Parameters of :class:`~tace.models.spherical.base.Product`. ``correlation``
        selects the maximum polynomial degree. ``num_hidden_channel`` selects
        the width and defaults to ``num_channel``.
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
        from .symmetric_contraction import mace_couplings

        if self.l1l2 is not None:
            raise NotImplementedError(
                "symmetric_contraction does not support explicit path selection. "
                "Set product_basis.l1l2 to null."
            )
        if self.correlation < 1:
            raise ValueError("symmetric_contraction requires a positive correlation.")
        if self.nonlinear is not None:
            raise ValueError("symmetric_contraction requires nonlinear=None.")

        self.linear_up = e3nnLinear(
            self.irreps_in, self.irreps_hidden, bias=self.use_bias
        )
        self.reshape = TransposeIrrepsLayout(
            self.irreps_hidden,
            source="mul_ir",
            target="mul_ir",
            flat_out=False,
            backend=eqx_backend("product"),
        )
        coupling_irreps = o3.Irreps([(1, ir) for _, ir in self.irreps_hidden])
        entries, counts = mace_couplings(
            coupling_irreps,
            o3.Irreps([(1, ir) for _, ir in self.irreps_coefs_out]),
            self.correlation,
            identical_inputs=True,
        )
        num_elements = 1 if self.agnostic else self.num_elements
        weights = [
            torch.randn(num_elements, count, self.num_hidden_channel) / count
            for count in counts
        ]
        self.product = UuuSymmetricContraction(
            self.irreps_hidden,
            self.irreps_coefs_out,
            entries,
            sum(counts),
        )
        self.weight = torch.nn.Parameter(
            torch.cat(weights, dim=1)
            if weights
            else torch.empty(num_elements, 0, self.num_hidden_channel)
        )
        self.linear = e3nnLinear(
            self.irreps_coefs_out, self.irreps_out, bias=self.use_bias
        )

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
        return self.apply_residual(output, sc, batch)


class AsymmetricContraction(Product):
    """Contract ordered factors with node-dependent MACE path and channel weights.

    Parameters
    ----------
    **kwargs
        Parameters of :class:`~tace.models.spherical.base.Product`.
        ``correlation`` sets the number of factors and ``num_hidden_channel``
        their width. Degree ``d`` uses the first ``d`` factors.
        Each path has one invariant coefficient per node and channel.

    Examples
    --------
    >>> PRODUCT["tace"] is PRODUCT["asymmetric_contraction"] is AsymmetricContraction
    True
    """

    def _setup(self):
        from .symmetric_contraction import mace_couplings

        if self.l1l2 is not None:
            raise NotImplementedError(
                "MACE contractions require product_basis.l1l2=null."
            )
        if self.correlation < 1 or self.nonlinear is not None:
            raise ValueError(
                "MACE contractions require positive correlation and nonlinear=None."
            )
        if o3.Irrep("0e") not in self.irreps_in:
            raise ValueError(
                "Node-dependent MACE weights require invariant scalar inputs."
            )

        backend = eqx_backend("product")
        inputs = o3.Irreps([(1, ir) for _, ir in self.irreps_hidden])
        outputs = o3.Irreps([(1, ir) for _, ir in self.irreps_coefs_out])
        entries, counts = mace_couplings(inputs, outputs, self.correlation)
        if not counts:
            raise ValueError("No MACE paths reach the requested output irreps.")
        self.num_paths = sum(counts)
        self.product = HornerContraction(
            entries, inputs.dim, outputs.dim, self.num_paths, backend
        )
        self.register_buffer(
            "path_counts",
            torch.tensor([n for n in counts for _ in range(n)]),
            persistent=False,
        )

        channels = self.num_hidden_channel
        factors = self.irreps_hidden * self.correlation
        projected = factors + o3.Irreps([(self.num_paths * channels, "0e")])
        grouped = projected.sort()
        slices = grouped.irreps.slices()
        self.gate_slice = slices[grouped.p[-1]]
        indices = [
            torch.arange(slices[i].start, slices[i].stop).view(channels, ir.dim).T
            for (_, ir), i in zip(factors, grouped.p)
        ]
        self.register_buffer(
            "factor_index", torch.cat(indices).flatten(), persistent=False
        )
        self.factor_shape = (self.correlation, inputs.dim, channels)
        self.linear_up = e3nnLinear(
            self.irreps_in.simplify(), grouped.irreps.simplify(), bias=self.use_bias
        )
        self.gate = ACTIVATION["scaled_silu"]()
        self.reshape = TransposeIrrepsLayout(
            self.irreps_coefs_out,
            source="ir_mul",
            target="mul_ir",
            flat_in=False,
            backend=backend,
        )
        self.linear = e3nnLinear(
            self.irreps_coefs_out, self.irreps_out, bias=self.use_bias
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        node_type: torch.Tensor,
        sc: torch.Tensor | None,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        projected = self.linear_up(node_feats)
        factors = (
            projected.index_select(-1, self.factor_index)
            .unflatten(-1, self.factor_shape)
            .unbind(1)
        )
        weights = (
            self.gate(projected[:, self.gate_slice]).unflatten(
                -1, (self.num_paths, self.num_hidden_channel)
            )
            / self.path_counts[:, None]
        )
        output = self.linear(self.reshape(self.product(factors, weights)))
        return self.apply_residual(output, sc, batch)


class FullyConnectedSymmetricContraction(PathProduct):
    """Couple repeated factors and linearly mix paths and channels at each order.

    Parameters
    ----------
    instructions : sequence of sequences, optional
        Ordered coupling paths for degrees two and above.
    **kwargs
        Parameters of :class:`~tace.models.spherical.base.Product`.
    use_reduced_path : bool, optional
        Keep a linearly independent basis of repeated-input CG paths at each
        order. Defaults to False.

    Examples
    --------
    >>> PRODUCT["cgtp"] is FullyConnectedSymmetricContraction
    True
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
                rows = 1 if self.agnostic else self.num_elements
                weight = flat_weights(
                    linear_weights(coef), coef.weight_shapes, node_feats
                ).reshape(rows, -1)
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
        return self.apply_residual(outs, sc, batch)


class FullyConnectedAsymmetricContraction(PathProduct):
    """Mix recursively coupled factors using one invariant gate per path and channel.

    Parameters
    ----------
    **kwargs
        Parameters of :class:`~tace.models.spherical.base.Product`.
    instructions : sequence of sequences, optional
        Ordered coupling paths for degrees two and above.
    use_reduced_path : bool, optional
        Apply the repeated-input CGTP path selection. Defaults to False.
        This restricts independent nonlinear factors; it is not an equivalent
        reparameterization of the unreduced model.

    Notes
    -----
    ``linear_up`` projects the product factors. ``linear_gate`` independently
    projects one invariant gate per path and channel before scaled SiLU.

    Examples
    --------
    >>> PRODUCT["nl_cgtp"] is FullyConnectedAsymmetricContraction
    True
    """

    use_generalized_cg = False
    _compiled_cg_rows = True

    def _setup(self) -> None:
        self.validate_instructions()
        if self.correlation < 1:
            raise ValueError("Nonlinear products require a positive correlation.")
        if self.nonlinear is not None:
            raise ValueError("Nonlinear products require nonlinear=None.")
        if not any(ir.is_scalar() for _, ir in self.irreps_in):
            raise ValueError("Nonlinear products require invariant scalar inputs.")

        self.num_inputs = self.correlation
        self.aces = torch.nn.ModuleList()
        self.coefs = torch.nn.ModuleList()
        coef = e3nnLinear if self.agnostic else e3nnElementLinear
        options = {} if self.agnostic else {"num_elements": self.num_elements}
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
            self.coefs.append(
                coef(
                    irreps.simplify(),
                    self.irreps_coefs_out,
                    bias=self.use_bias,
                    **options,
                )
            )
            offset = sum(mul for mul, _ in irreps)
            self.gate_slices.append((self.weight_numel, self.weight_numel + offset))
            self.weight_numel += offset

        irreps_up = self._set_product_indices()
        self.linear_up = e3nnLinear(
            self.irreps_in.simplify(),
            irreps_up,
            bias=self.use_bias,
        )
        self.linear_gate = e3nnLinear(
            self.irreps_in.simplify(),
            f"{self.weight_numel}x0e",
            bias=self.use_bias,
        )
        self.gate = ACTIVATION["scaled_silu"]()
        self.linear = e3nnLinear(
            self.irreps_coefs_out, self.irreps_out, bias=self.use_bias
        )
        if self.use_generalized_cg:
            self.generalized = self.build_generalized(False)
        self._configure_eqx()

    def _set_product_indices(self, device=None):
        self.factor_dim = self.irreps_hidden.dim
        irreps_up = type(self.irreps_hidden)(list(self.irreps_hidden) * self.num_inputs)
        grouped, indices = _group_projection(irreps_up, device)
        self.register_buffer("factor_index", indices, persistent=False)
        for degree, irreps in enumerate(
            [self.irreps_hidden, *(tp.irreps_out for tp in self.aces)], start=1
        ):
            indices, offset = [], 0
            for mul, ir in irreps:
                indices.extend(
                    offset + channel for channel in range(mul) for _ in range(ir.dim)
                )
                offset += mul
            self.register_buffer(
                f"gate_index_{degree}",
                torch.tensor(indices, dtype=torch.long, device=device),
                persistent=False,
            )
        return grouped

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
        from atomfuse.models.tace.nonlinear_ace import (
            build,
            build_product,
        )

        self.eqx_metadata, self.eqx_bindings = build(self)
        if not self.use_generalized_cg:
            self.eqx_products = tuple(
                (build_product(product.tp), product.irreps_out.dim)
                for product in self.aces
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
                for layer in (
                    self.linear_up,
                    self.linear_gate,
                    *self.coefs,
                    self.linear,
                )
            )
        ):
            from atomfuse.models.tace.nonlinear_ace import run

            output = run(self, node_feats, node_type)
        else:
            projected = self.linear_up(node_feats).index_select(-1, self.factor_index)
            weight = self.gate(self.linear_gate(node_feats))
            factors = projected.reshape(
                node_feats.shape[0], self.num_inputs, self.factor_dim
            )
            corr = factors[:, 0]
            start, stop = self.gate_slices[0]
            coef_args = () if self.agnostic else (node_type,)
            output = self.coefs[0](
                corr * weight[:, start:stop][:, self.gate_index_1], *coef_args
            )
            fused_products = (
                self._compiled_cg_rows
                and hasattr(self, "eqx_products")
                and not self.use_generalized_cg
                and node_feats.is_cuda
                and node_feats.dtype in (torch.float32, torch.float64)
                and acceleration_enabled("eqx", kernel="product")
                and self.training
                and acceleration_enabled("compile")
            )
            if fused_products:
                from equivariantx.ops.common.channel_product import channel_product
            expanded = (
                self.generalized(*factors.unbind(1)) if self.use_generalized_cg else ()
            )
            for index, (product, linear) in enumerate(zip(self.aces, self.coefs[1:])):
                factor = factors[:, index + 1]
                if self.use_generalized_cg:
                    corr = expanded[index + 1]
                elif fused_products:
                    metadata, output_dim = self.eqx_products[index]
                    corr = channel_product(
                        metadata,
                        repr((((0, 1, 2), 2, 0, 0),)),
                        [corr, factor, corr.new_empty((0, output_dim))],
                    )[0]
                else:
                    corr = product(corr, factor)
                start, stop = self.gate_slices[index + 1]
                gate = weight[:, start:stop].index_select(
                    -1, getattr(self, f"gate_index_{index + 2}")
                )
                output = output + linear(corr * gate, *coef_args)
            output = self.linear(output)
        return self.apply_residual(output, sc, batch)


class FactorizedContraction(Product):
    """Recursively contract spherical factors using an EQX tensor product."""

    independent_inputs = False

    def _setup(self):
        if self.l1l2 is not None or self.nonlinear is not None:
            raise ValueError(
                "Matrix and Gaunt products require l1l2=null and nonlinear=null."
            )
        if self.correlation < 1:
            raise ValueError("Product correlation must be positive.")
        if self.independent_inputs and not any(
            ir.is_scalar() for _, ir in self.irreps_in
        ):
            raise ValueError(
                "Node-dependent coefficients require invariant scalar inputs."
            )

        def hidden(irreps):
            return o3.Irreps(
                [
                    (self.num_hidden_channel, ir)
                    for ir in sorted({ir for _, ir in irreps})
                ]
            )

        factors = hidden(self.irreps_in)
        order = factors
        readout = factors
        self.products = torch.nn.ModuleList()
        for target in self.irreps_tp_out_list:
            output = hidden(target)
            self.products.append(
                self.tensor_product(
                    order,
                    factors,
                    output,
                    internal_weights=False,
                    shared_weights=False,
                    backend=eqx_backend("product"),
                )
            )
            readout = readout + output
            order = output
        self.weight_sizes = (
            factors.num_irreps,
            *(tp.weight_numel for tp in self.products),
        )
        self.factor_dim = factors.dim
        dims = [ir.dim for mul, ir in factors for _ in range(mul)]
        self.register_buffer(
            "first_weight_index",
            torch.arange(len(dims)).repeat_interleave(
                torch.tensor(dims), output_size=factors.dim
            ),
            persistent=False,
        )
        if self.independent_inputs:
            projection, indices = _group_projection(
                o3.Irreps([(sum(self.weight_sizes), "0e")]) + factors * self.correlation
            )
            self.register_buffer("factor_index", indices, persistent=False)
            self.gate = ACTIVATION["scaled_silu"]()
        else:
            projection = factors
            self.embedding = torch.nn.Embedding(
                1 if self.agnostic else self.num_elements, sum(self.weight_sizes)
            )
        self.linear_up = e3nnLinear(self.irreps_in, projection, bias=self.use_bias)
        self.linear = e3nnLinear(readout, self.irreps_out, bias=self.use_bias)

    def forward(
        self,
        node_feats: torch.Tensor,
        node_type: torch.Tensor,
        sc: torch.Tensor | None,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        projected = self.linear_up(node_feats)
        if self.independent_inputs:
            projected = projected.index_select(-1, self.factor_index)
            gates, features = projected.split(
                (sum(self.weight_sizes), self.factor_dim * self.correlation), -1
            )
            weights = self.gate(gates)
            factors = features.split(self.factor_dim, -1)
        else:
            weights = (
                self.embedding.weight if self.agnostic else self.embedding(node_type)
            )
            factors = (projected,) * self.correlation
        weights = weights.split(self.weight_sizes, -1)
        current = factors[0]
        terms = [current * weights[0].index_select(-1, self.first_weight_index)]
        for product, factor, weight in zip(self.products, factors[1:], weights[1:]):
            current = product(current, factor, weight)
            terms.append(current)
        output = self.linear(torch.cat(terms, -1))
        return self.apply_residual(output, sc, batch)


class MatrixSymmetricContraction(FactorizedContraction):
    """Contract a repeated spherical factor using EQX matrix products.

    Parameters
    ----------
    **kwargs
        :class:`~tace.models.spherical.base.Product` options. ``agnostic=True``
        shares the coefficients across elements.

    Examples
    --------
    >>> PRODUCT["mtp"] is MatrixSymmetricContraction
    True
    """

    tensor_product = MatrixTensorProduct


class MatrixAsymmetricContraction(MatrixSymmetricContraction):
    """Contract independently projected factors with node-conditioned matrix products.

    Parameters
    ----------
    **kwargs
        :class:`~tace.models.spherical.base.Product` options. ``correlation``
        sets the number of ordered factors.

    Examples
    --------
    >>> PRODUCT["nl_mtp"] is MatrixAsymmetricContraction
    True
    """

    independent_inputs = True


class GauntSymmetricContraction(FactorizedContraction):
    """Contract a repeated spherical factor using EQX Gaunt products.

    Parameters
    ----------
    **kwargs
        :class:`~tace.models.spherical.base.Product` options. ``agnostic=True``
        shares the coefficients across elements.

    Examples
    --------
    >>> PRODUCT["gtp"] is GauntSymmetricContraction
    True
    """

    tensor_product = GauntTensorProduct


class GauntAsymmetricContraction(GauntSymmetricContraction):
    """Contract independently projected factors with node-conditioned Gaunt products.

    Parameters
    ----------
    **kwargs
        :class:`~tace.models.spherical.base.Product` options. ``correlation``
        sets the number of ordered factors.

    Examples
    --------
    >>> PRODUCT["nl_gtp"] is GauntAsymmetricContraction
    True
    """

    independent_inputs = True


PRODUCT: dict[str, type[Product]] = {
    "symmetric_contraction": SymmetricContraction,
    "asymmetric_contraction": AsymmetricContraction,
    "cgtp": FullyConnectedSymmetricContraction,
    "nl_cgtp": FullyConnectedAsymmetricContraction,
    "matrix_symmetric_contraction": MatrixSymmetricContraction,
    "matrix_asymmetric_contraction": MatrixAsymmetricContraction,
    "gaunt_symmetric_contraction": GauntSymmetricContraction,
    "gaunt_asymmetric_contraction": GauntAsymmetricContraction,
}

PRODUCT_ALIASES = {
    "coupled": "cgtp",
    "mace": "symmetric_contraction",
    "tace": "asymmetric_contraction",
    "mtp": "matrix_symmetric_contraction",
    "nl_mtp": "matrix_asymmetric_contraction",
    "gtp": "gaunt_symmetric_contraction",
    "nl_gtp": "gaunt_asymmetric_contraction",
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
