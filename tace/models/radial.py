################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
import re
from typing import Union

import ase.data
import torch

from equivariantx.nn import SphericalBesselBasis
from tace.utils.torch_scatter import scatter_sum

from .physical_basis import ExpWeightedjnSphericalBesselBasis, SpacePhysicalBasis


class jnSphericalBesselBasis(SphericalBesselBasis):
    def forward(
        self,
        r: torch.Tensor,
        node_type: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        *,
        derivative: int = 0,
    ) -> torch.Tensor:
        return super().forward(r, derivative=derivative)


class j0SphericalBesselBasis(jnSphericalBesselBasis):
    def __init__(
        self,
        cutoff: float = 6.0,
        num_basis: int | None = None,
        *,
        max_eigenvalue: float | None = None,
    ):
        super().__init__(cutoff, 0, num_basis, max_eigenvalue=max_eigenvalue)


class GaussianBasis(torch.nn.Module):
    def __init__(
        self,
        cutoff: float = 6.0,
        num_basis: int = 64,
        width: float = 1.0,
    ) -> None:
        super().__init__()
        self.cutoff = cutoff
        self.num_basis = num_basis
        self.width = width
        if num_basis < 1:
            raise ValueError("num_basis must be positive.")
        offset = torch.linspace(0.0, cutoff, num_basis, dtype=torch.float64)
        spacing = float(cutoff) / max(num_basis - 1, 1)
        self.coeff = -0.5 / (width * spacing) ** 2
        self.register_buffer("offset", offset, persistent=False)

    def forward(
        self,
        r: torch.Tensor,
        node_type: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
    ) -> torch.Tensor:  # [..., 1]
        r = r - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(r, 2))

    def __repr__(self):
        return f"{self.__class__.__name__}(cutoff={self.cutoff}, width={self.width})"


class CosineCutoff(torch.nn.Module):
    """
    f(1) = f'(1) = 0
    """

    def __init__(self, cutoff: float) -> None:
        super().__init__()
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=torch.float64))

    def forward(
        self, x: torch.Tensor, cutoff: Union[torch.Tensor, None] = None
    ) -> torch.Tensor:
        if cutoff is None:
            cutoff = self.cutoff
        return self.calculate_envelope(x, cutoff)

    @staticmethod
    def calculate_envelope(r_ij: torch.Tensor, cutoff: torch.Tensor) -> torch.Tensor:
        inside = r_ij < cutoff
        gap = torch.where(inside, (cutoff - r_ij) / cutoff, 0.0)
        return torch.sin((math.pi / 2) * gap).square() * inside

    def __repr__(self):
        return f"{self.__class__.__name__}(cutoff={self.cutoff})"


class MollifierCutoff(torch.nn.Module):
    """
    f(1) = f'(1) = ... = f^n(1) = 0
    """

    def __init__(self, cutoff: float) -> None:
        super().__init__()
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=torch.float64))

    def forward(
        self, x: torch.Tensor, cutoff: Union[torch.Tensor, None] = None
    ) -> torch.Tensor:
        if cutoff is None:
            cutoff = self.cutoff
        return self.calculate_envelope(x, cutoff)

    @staticmethod
    def calculate_envelope(r_ij: torch.Tensor, cutoff: torch.Tensor) -> torch.Tensor:
        inside = r_ij < cutoff
        x = torch.where(inside, r_ij / cutoff, 0.0)
        gap = torch.where(inside, (cutoff - r_ij) / cutoff, 1.0)
        denominator = gap * (1 + x)
        # Once exp underflows, differentiating large reciprocal powers can
        # otherwise form 0*inf even though the envelope and its limit are zero.
        active = inside & (torch.exp(1 - denominator.reciprocal()) > 0)
        denominator = torch.where(active, denominator, 1.0)
        return torch.exp(1 - denominator.reciprocal()) * active

    def __repr__(self):
        return f"{self.__class__.__name__}(cutoff={self.cutoff})"


class C2PolynomialCutoff(torch.nn.Module):
    """
    f(1) = f'(1) = f''(1) = 0
    Envelope function(PolynomialCutoff funciton) is proposed
    in the DimeNet: https://www.cs.cit.tum.de/daml/dimenet/
    """

    def __init__(self, cutoff: float, p: int = 5):
        super().__init__()
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        self.polynomial_power = int(p)
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=torch.float64))

    def forward(
        self, x: torch.Tensor, cutoff: Union[torch.Tensor, None] = None
    ) -> torch.Tensor:
        if cutoff is None:
            cutoff = self.cutoff
        return self.calculate_envelope(x, cutoff, self.polynomial_power)

    @staticmethod
    def calculate_envelope(
        r_ij: torch.Tensor, cutoff: torch.Tensor, p: int
    ) -> torch.Tensor:
        inside = r_ij < cutoff
        x = torch.where(inside, r_ij / cutoff, 0.0)
        gap = torch.where(inside, (cutoff - r_ij) / cutoff, 0.0)
        polynomial = torch.zeros_like(x)
        for k in range(p - 1, -1, -1):
            polynomial = polynomial * x + (k + 1) * (k + 2) / 2
        return gap.pow(3) * polynomial

    def legacy_forward(
        self, x: torch.Tensor, cutoff: Union[torch.Tensor, None] = None
    ) -> torch.Tensor:
        if cutoff is None:
            cutoff = self.cutoff
        return self.legacy_calculate_envelope(x, cutoff, self.p.to(torch.int))

    @staticmethod
    def legacy_calculate_envelope(
        r_ij: torch.Tensor, cutoff: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        x = r_ij / cutoff  # [edge, 1]
        envelope = (
            1.0
            - ((p + 1.0) * (p + 2.0) / 2.0) * torch.pow(x, p)
            + p * (p + 2.0) * torch.pow(x, p + 1)
            - (p * (p + 1.0) / 2) * torch.pow(x, p + 2)
        )
        return envelope * (r_ij < cutoff)

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p}, cutoff={self.cutoff})"


class C3PolynomialCutoff(torch.nn.Module):
    """
    Considering matbench has f'''(x), the undetermined coefficient can yield c3
    f(1) = f'(1) = f''(1) = f'''(1) = 0
    """

    def __init__(self, cutoff: float, p: int = 6):
        super().__init__()
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        self.polynomial_power = int(p)
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=torch.float64))

    def forward(
        self, x: torch.Tensor, cutoff: Union[torch.Tensor, None] = None
    ) -> torch.Tensor:
        if cutoff is None:
            cutoff = self.cutoff
        return self.calculate_envelope(x, cutoff, self.polynomial_power)

    @staticmethod
    def calculate_envelope(
        r_ij: torch.Tensor, cutoff: torch.Tensor, p: int
    ) -> torch.Tensor:
        inside = r_ij < cutoff
        x = torch.where(inside, r_ij / cutoff, 0.0)
        gap = torch.where(inside, (cutoff - r_ij) / cutoff, 0.0)
        polynomial = torch.zeros_like(x)
        for k in range(p - 1, -1, -1):
            polynomial = polynomial * x + (k + 1) * (k + 2) * (k + 3) / 6
        return gap.pow(4) * polynomial

    def legacy_forward(
        self, x: torch.Tensor, cutoff: Union[torch.Tensor, None] = None
    ) -> torch.Tensor:
        """Evaluate the original expanded polynomial for comparison."""
        if cutoff is None:
            cutoff = self.cutoff
        return self.legacy_calculate_envelope(x, cutoff, self.p.to(torch.int))

    @staticmethod
    def legacy_calculate_envelope(
        r_ij: torch.Tensor, cutoff: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        """Original expanded C3 polynomial; unused by the execution path."""
        x = r_ij / cutoff

        # coefficients
        a = -((p + 1.0) * (p + 2.0) * (p + 3.0) / 6.0)
        b = p * (p + 2.0) * (p + 3.0) / 2.0
        c = -(p * (p + 1.0) * (p + 3.0) / 2.0)
        d = p * (p + 1.0) * (p + 2.0) / 6.0

        envelope = (
            1.0
            + a * torch.pow(x, p)
            + b * torch.pow(x, p + 1)
            + c * torch.pow(x, p + 2)
            + d * torch.pow(x, p + 3)
        )

        return envelope * (r_ij < cutoff)

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p}, cutoff={self.cutoff})"


class SmoothDynamicCutoff(torch.nn.Module):
    """See https://arxiv.org/abs/2601.21147"""

    def __init__(
        self,
        r_max: float,
        cutoff_fn: torch.nn.Module,
        mu: float,
        sigma: float = 4,
        alpha: float = 10.0,
        p: int = 50,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.r_max = r_max
        self.cutoff_fn = cutoff_fn
        self.mu = mu
        self.sigma = sigma
        self.alpha = alpha
        self.eps = eps
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        self.polynomial_power = int(p)
        self.coef = 1.0 / (self.sigma * math.sqrt(2 * math.pi))

    def __repr__(self):
        return f"{self.__class__.__name__}(mu={self.mu}, sigma={self.sigma}, alpha={self.alpha}, p={self.p.item()})"

    def _group_distances(self, target, edge_length, num_nodes):
        """
        (edge,) -> (node, kmax​)
            r_grouped  # (N, k_max)
            mask       # (N, k_max)  actual negitbor
        """
        edge_length = edge_length.squeeze(-1)
        perm = torch.argsort(target)
        target = target[perm]
        edge_length = edge_length[perm]

        ones = torch.ones_like(target)
        num_neighbors = scatter_sum(ones, target, dim=0, dim_size=num_nodes)
        k_max = num_neighbors.max().item()

        cum = torch.cumsum(num_neighbors, dim=0)
        start = cum - num_neighbors  # each node's edge start at which idx

        edge_pos = torch.arange(len(target), device=target.device)  # global edge_idx
        local_idx = edge_pos - start[target]

        node_length = torch.zeros(
            num_nodes,
            k_max,
            device=edge_length.device,
            dtype=edge_length.dtype,
        )

        node_length[target, local_idx] = edge_length

        mask = node_length > 0
        return node_length, mask, target, perm

    def _soft_rank(
        self, node_length: torch.Tensor, mask: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        k = node_length.size(1)
        dr = node_length.unsqueeze(-1) - node_length.unsqueeze(
            -2
        )  # diff[v, u, t] = r_uv - r_tv
        S = torch.sigmoid(self.alpha * dr)
        eye = torch.eye(k, device=S.device).bool()
        S = S * (~eye.unsqueeze(0))
        p = p.unsqueeze(-2)
        R = (S * p).sum(dim=-1)
        return R

    def _gaussian_weight(self, R):
        return self.coef * torch.exp(-0.5 * ((R - self.mu) / self.sigma) ** 2)

    def _compute_node_cutoff(self, node_length, mask):
        p = (
            self.cutoff_fn.calculate_envelope(
                node_length, cutoff=self.cutoff_fn.cutoff, p=self.polynomial_power
            )
            * mask
        )
        R = self._soft_rank(node_length, mask, p)
        w = self._gaussian_weight(R) * mask
        wp = w * p
        numerator = (wp * node_length).sum(dim=-1) + self.r_max * self.eps
        denominator = wp.sum(dim=-1) + self.eps
        c_node = numerator / denominator  # (N,)

        return c_node

    def forward(
        self,
        edge_length: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:

        node_length, mask, sorted_target, perm = self._group_distances(
            edge_index[1],
            edge_length,
            num_nodes,
        )
        dcutoff = self._compute_node_cutoff(node_length, mask)
        dcutoff = dcutoff[sorted_target]
        inv_perm = torch.argsort(perm)
        dcutoff = dcutoff[inv_perm]

        return dcutoff.unsqueeze(-1)


class AgnesiTransform(torch.nn.Module):
    """
    See https://doi.org/10.1063/5.0158783
    """

    def __init__(
        self,
        q: float = 0.9183,
        p: float = 4.5791,
        a: float = 1.0805,
        trainable=False,
    ):
        super().__init__()
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                ase.data.covalent_radii,
                dtype=torch.float64,
            ),
        )
        if trainable:
            self.a = torch.nn.Parameter(torch.tensor(a, dtype=torch.float64))
            self.q = torch.nn.Parameter(torch.tensor(q, dtype=torch.float64))
            self.p = torch.nn.Parameter(torch.tensor(p, dtype=torch.float64))
        else:
            self.register_buffer("q", torch.tensor(q, dtype=torch.float64))
            self.register_buffer("p", torch.tensor(p, dtype=torch.float64))
            self.register_buffer("a", torch.tensor(a, dtype=torch.float64))

    def forward(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        source = edge_index[0]
        target = edge_index[1]
        node_atomic_numbers = atomic_numbers[node_type].unsqueeze(-1)
        Z_u = node_atomic_numbers[source]
        Z_v = node_atomic_numbers[target]
        r_0: torch.Tensor = 0.5 * (self.covalent_radii[Z_u] + self.covalent_radii[Z_v])
        r_over_r_0 = x / r_0
        return (
            1
            + (
                self.a
                * torch.pow(r_over_r_0, self.q)
                / (1 + torch.pow(r_over_r_0, self.q - self.p))
            )
        ).reciprocal_()

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(a={self.a:.4f}, q={self.q:.4f}, p={self.p:.4f})"
        )


class SoftTransform(torch.nn.Module):
    """
    See https://doi.org/10.1063/5.0158783
    """

    def __init__(self, a: float = 0.2, b: float = 3.0, trainable=False):
        super().__init__()
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                ase.data.covalent_radii,
                dtype=torch.float64,
            ),
        )
        if trainable:
            self.a = torch.nn.Parameter(torch.tensor(a, dtype=torch.float64))
            self.b = torch.nn.Parameter(torch.tensor(b, dtype=torch.float64))
        else:
            self.register_buffer("a", torch.tensor(a, dtype=torch.float64))
            self.register_buffer("b", torch.tensor(b, dtype=torch.float64))

    def forward(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        source = edge_index[0]
        target = edge_index[1]
        node_atomic_numbers = atomic_numbers[node_type].unsqueeze(-1)
        Z_u = node_atomic_numbers[source]
        Z_v = node_atomic_numbers[target]
        r_0 = (self.covalent_radii[Z_u] + self.covalent_radii[Z_v]) / 4
        r_over_r_0 = x / r_0
        y = (
            x
            + (1 / 2) * torch.tanh(-r_over_r_0 - self.a * torch.pow(r_over_r_0, self.b))
            + 1 / 2
        )
        return y

    def __repr__(self):
        return f"{self.__class__.__name__}(a={self.a.item()}, b={self.b.item()})"


class SmoothFloorTransform(torch.nn.Module):
    """
    See https://github.com/Tencent-Hunyuan/Hyra-results/
    """

    def __init__(self, p: int = 5, *, r_min: float = 0.55, r_max: float = 0.95) -> None:
        super().__init__()
        self.check_power(p)
        if not (0 <= r_min < r_max and math.isfinite(r_max)):
            raise ValueError(
                "SmoothFloor requires finite radii with 0 <= r_min < r_max."
            )
        self.p = p
        self.r_min = float(r_min)
        self.r_max = float(r_max)

    @staticmethod
    def check_power(p: int) -> None:
        if type(p) is not int or p < 4:
            raise ValueError("SmoothFloor requires an integer polynomial_cutoff >= 4.")

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        width = self.r_max - self.r_min
        t = ((distance - self.r_min) / width).clamp(0, 1)
        u = 1 - t
        p = self.p
        b = p * (p - 1) // 2
        c = (p + 1) * b // 3
        bridge = t.pow(p) * (1 + u * (p - 1 + u * (b + u * c)))
        return torch.where(
            distance >= self.r_max, distance, self.r_min + width * bridge
        )


class AttenuationTransform(torch.nn.Module):
    """
    See https://arxiv.org/abs/2601.15492
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "covalent_radii", torch.tensor(ase.data.covalent_radii, dtype=torch.float64)
        )
        self.raw_exponents = torch.nn.Parameter(
            torch.tensor([-15.2013, 3.2139], dtype=torch.float64)
        )

    def forward(
        self,
        edge_length: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        source, target = edge_index
        radii = self.covalent_radii[atomic_numbers[node_type]].to(edge_length.dtype)
        t = edge_length / (radii[source] + radii[target]).reshape_as(edge_length)
        u, v = torch.nn.functional.softplus(
            self.raw_exponents.to(edge_length.dtype), beta=0.5
        ).unbind()
        p, q = 1 + u, 1 + v
        a = 2 * (u + v + 2 * u * v) / (p * (p + 1) + q * (q + 1))
        positive = t > 0
        t = torch.where(positive, t, 1.0)
        # Rescale all three terms by the same power so none diverges at the core.
        shift = torch.where(t < 1, torch.maximum(p, q), 0.0)
        numerator = a * t.pow(shift)
        log_t = t.log()
        value = numerator / (
            numerator + ((shift - p) * log_t).exp() + ((shift - q) * log_t).exp()
        )
        return torch.where(positive, value, 0.0)


class ZBLBasis(torch.nn.Module):
    """
    See https://docs.lammps.org/pair_zbl.html
    """

    p: torch.Tensor
    geometry_precision = True

    def __init__(self, cutoff_fn: str, trainable: bool = False, p: int = 5):
        super().__init__()
        # Pre-calculate the p coefficients for the ZBL potential
        self.register_buffer(
            "c",
            torch.tensor([0.1818, 0.5099, 0.2802, 0.02817], dtype=torch.float64),
        )
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        self.polynomial_power = int(p)
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                ase.data.covalent_radii,
                dtype=torch.float64,
            ),
        )
        self.trainable = trainable
        if trainable:
            self.a_exp = torch.nn.Parameter(torch.tensor(0.300, dtype=torch.float64))
            self.a_prefactor = torch.nn.Parameter(
                torch.tensor(0.4543, dtype=torch.float64)
            )
        else:
            self.register_buffer("a_exp", torch.tensor(0.300, dtype=torch.float64))
            self.register_buffer(
                "a_prefactor", torch.tensor(0.4543, dtype=torch.float64)
            )

        self.is_polynomial_cutoff = False
        if cutoff_fn == "mollifier":
            self.cutoff_fn = MollifierCutoff.calculate_envelope
        elif cutoff_fn == "cosine":
            self.cutoff_fn = CosineCutoff.calculate_envelope
        elif cutoff_fn == "c3poly":
            self.is_polynomial_cutoff = True
            self.cutoff_fn = C3PolynomialCutoff.calculate_envelope
        else:
            self.is_polynomial_cutoff = True
            self.cutoff_fn = C2PolynomialCutoff.calculate_envelope

    def forward(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        source = edge_index[0]
        target = edge_index[1]
        node_atomic_numbers = atomic_numbers[node_type].unsqueeze(-1)
        Z_u = node_atomic_numbers[source]
        Z_v = node_atomic_numbers[target]
        x = x.reshape_as(Z_u)
        r_max = self.covalent_radii[Z_u] + self.covalent_radii[Z_v]
        Z_u = Z_u.to(dtype=x.dtype)
        Z_v = Z_v.to(dtype=x.dtype)
        a = (
            self.a_prefactor
            * 0.529
            / (torch.pow(Z_u, self.a_exp) + torch.pow(Z_v, self.a_exp))
        )
        r_over_a = x / a
        phi = (
            self.c[0] * torch.exp(-3.2 * r_over_a)
            + self.c[1] * torch.exp(-0.9423 * r_over_a)
            + self.c[2] * torch.exp(-0.4028 * r_over_a)
            + self.c[3] * torch.exp(-0.2016 * r_over_a)
        )
        v_edges = (14.3996 * Z_u * Z_v) / x * phi
        if self.is_polynomial_cutoff:
            envelope = self.cutoff_fn(x, r_max, self.polynomial_power)
        else:
            envelope = self.cutoff_fn(x, r_max)
        v_edges = 0.5 * v_edges * envelope
        V_ZBL = scatter_sum(v_edges, target, dim=0, dim_size=node_type.size(0))
        return V_ZBL.squeeze(-1)

    def __repr__(self):
        return f"{self.__class__.__name__}(trainable={self.trainable})"


# class ZBLBasis(torch.nn.Module):
#     p: torch.Tensor
#     geometry_precision = True
#     # (name, fixed value, trainable initial value or None to keep fixed)
#     screening_parameters = (
#         ("c", (0.1818, 0.5099, 0.2802, 0.02817), (0.1663,) * 4),
#         ("a_exp", 0.300, 0.0842),
#         ("a_prefactor", 0.4543, 0.4546),
#         ("decay_rates", (3.2, 0.9423, 0.4028, 0.2016), (0.0354,) * 4),
#     )

#     def __init__(self, cutoff_fn: str, trainable: bool = False, p: int = 5):
#         super().__init__()
#         self.trainable = trainable
#         for name, fixed, fitted in self.screening_parameters:
#             learn = trainable and fitted is not None
#             value = torch.tensor(fitted if learn else fixed, dtype=torch.float64)
#             if learn:
#                 self.register_parameter(name, torch.nn.Parameter(value))
#             else:
#                 self.register_buffer(name, value, persistent=name != "decay_rates")
#         self.register_buffer("p", torch.tensor(p, dtype=torch.int))
#         self.polynomial_power = int(p)
#         self.register_buffer(
#             "covalent_radii",
#             torch.tensor(
#                 ase.data.covalent_radii,
#                 dtype=torch.float64,
#             ),
#         )
#         self.is_polynomial_cutoff = False
#         if cutoff_fn == "mollifier":
#             self.cutoff_fn = MollifierCutoff.calculate_envelope
#         elif cutoff_fn == "cosine":
#             self.cutoff_fn = CosineCutoff.calculate_envelope
#         elif cutoff_fn == "c3poly":
#             self.is_polynomial_cutoff = True
#             self.cutoff_fn = C3PolynomialCutoff.calculate_envelope
#         else:
#             self.is_polynomial_cutoff = True
#             self.cutoff_fn = C2PolynomialCutoff.calculate_envelope

#     def forward(
#         self,
#         x: torch.Tensor,
#         node_type: torch.Tensor,
#         edge_index: torch.Tensor,
#         atomic_numbers: torch.Tensor,
#     ) -> torch.Tensor:
#         source = edge_index[0]
#         target = edge_index[1]
#         node_atomic_numbers = atomic_numbers[node_type].unsqueeze(-1)
#         Z_u = node_atomic_numbers[source]
#         Z_v = node_atomic_numbers[target]
#         x = x.reshape_as(Z_u)
#         r_max = self.covalent_radii[Z_u] + self.covalent_radii[Z_v]
#         Z_u = Z_u.to(dtype=x.dtype)
#         Z_v = Z_v.to(dtype=x.dtype)
#         a = (
#             self.a_prefactor
#             * 0.529
#             / (torch.pow(Z_u, self.a_exp) + torch.pow(Z_v, self.a_exp))
#         )
#         r_over_a = x / a
#         phi = sum(
#             c * torch.exp(-rate * r_over_a) for c, rate in zip(self.c, self.decay_rates)
#         )
#         v_edges = (14.3996 * Z_u * Z_v) / x * phi
#         if self.is_polynomial_cutoff:
#             envelope = self.cutoff_fn(x, r_max, self.polynomial_power)
#         else:
#             envelope = self.cutoff_fn(x, r_max)
#         v_edges = 0.5 * v_edges * envelope
#         V_ZBL = scatter_sum(v_edges, target, dim=0, dim_size=node_type.size(0))
#         return V_ZBL.squeeze(-1)

#     def __repr__(self):
#         return f"{self.__class__.__name__}(trainable={self.trainable})"


class RadialBasis(torch.nn.Module):
    """Expand interatomic distances in radial modes and evaluate the cutoff.

    Parameters
    ----------
    cutoff : float
        Interaction radius in angstroms.
    radial_basis : str
        Fixed Bessel order, ``jn``, ``spb``, ``ejn``, or ``gaussian``.
    distance_transform : str, optional
        ``Agnesi``, ``Soft`` and ``SmoothFloor`` transform the basis input only.
        ``Attenuation`` scales the output convolution weights.
    polynomial_cutoff : int
        Power of the polynomial cutoff.
    gaussian_width : float, default 1.0
        Gaussian standard deviation in units of the spacing between centers.
        For a single center the spacing is the cutoff.
    num_basis : int or list of int, optional
        Explicit width, or one width per edge harmonic degree for ``jn``
        and the physical bases. Mutually exclusive with ``max_eigenvalue``.
    max_eigenvalue : float, optional
        Inclusive spectral threshold in inverse square angstroms for the
        unweighted Bessel modes, or dimensionless units for ``spb`` and ``ejn``.
        Defaults to the eighth degree-zero eigenvalue rounded up to an integer.
    trainable : bool, optional
        Learn the frequencies of ``jn`` or a positive Bessel order.
        Standalone ``j0`` and ``bessel`` remain fixed.
    lmax : int
        Maximum edge harmonic degree for degree-specific bases.
    atomic_numbers : list of int, optional
        Element vocabulary for the ``ejn`` distance scaling.

    Examples
    --------
    >>> RadialBasis(radial_basis="jn", lmax=3).widths
    (8, 7, 7, 6)
    """

    geometry_precision = True

    def __init__(
        self,
        cutoff: float = 6.0,
        num_basis: int | list[int] | None = None,
        polynomial_cutoff: int = 5,
        radial_basis: str = "j0",
        distance_transform=None,
        trainable: bool = False,
        apply_cutoff: bool = True,
        cutoff_fn: str = "mollifier",  # ['cosine', 'mollifier', 'polynomial']
        gaussian_width: float = 1.0,
        lmax: int = 0,
        max_eigenvalue: float | None = None,
        use_interpolation: bool = False,
        atomic_numbers: list[int] | None = None,
    ):
        super().__init__()

        assert isinstance(trainable, bool)
        assert isinstance(apply_cutoff, bool)
        self.use_atomic_numbers = radial_basis == "spb" or (
            radial_basis == "ejn" and atomic_numbers is None
        )
        self.check_radial_selection(
            num_basis, max_eigenvalue, radial_basis, distance_transform
        )
        if use_interpolation and radial_basis != "spb":
            raise ValueError("use_interpolation requires radial_basis='spb'.")

        if cutoff_fn == "mollifier":
            self.cutoff_fn = MollifierCutoff(cutoff=cutoff)
        elif cutoff_fn == "cosine":
            self.cutoff_fn = CosineCutoff(cutoff=cutoff)
        elif cutoff_fn == "c3poly":
            self.cutoff_fn = C3PolynomialCutoff(cutoff=cutoff, p=polynomial_cutoff)
        else:
            self.cutoff_fn = C2PolynomialCutoff(cutoff=cutoff, p=polynomial_cutoff)

        self.widths = None
        if radial_basis in ("spb", "ejn"):
            if trainable or distance_transform not in (None, "Attenuation"):
                raise ValueError(
                    f"{radial_basis} uses fixed eigenfunctions and its own distance transform."
                )
            self.radial_fn = (
                SpacePhysicalBasis(
                    cutoff, lmax, num_basis, max_eigenvalue, use_interpolation
                )
                if radial_basis == "spb"
                else ExpWeightedjnSphericalBesselBasis(
                    cutoff, lmax, atomic_numbers, num_basis, max_eigenvalue
                )
            )
            self.widths = self.radial_fn.widths
        elif radial_basis == "jn":
            if type(lmax) is not int or lmax < 0:
                raise ValueError("jn requires a nonnegative integer lmax.")
            if num_basis is not None and (
                not isinstance(num_basis, (list, tuple))
                or len(num_basis) != lmax + 1
                or any(type(k) is not int or k <= 0 for k in num_basis)
            ):
                raise ValueError(
                    "jn requires num_radial_basis to contain lmax + 1 positive integers."
                )
            self.radial_fn = jnSphericalBesselBasis(
                cutoff,
                tuple(range(lmax + 1)),
                num_basis,
                trainable,
                max_eigenvalue=max_eigenvalue,
            )
            self.widths = self.radial_fn.widths
        elif radial_basis == "bessel" or re.fullmatch(
            r"j(0|[1-9][0-9]*)", radial_basis
        ):
            degree = 0 if radial_basis == "bessel" else int(radial_basis[1:])
            if num_basis is not None and (type(num_basis) is not int or num_basis <= 0):
                raise ValueError("num_basis must be a positive integer.")
            if degree == 0:
                self.radial_fn = j0SphericalBesselBasis(
                    cutoff, num_basis, max_eigenvalue=max_eigenvalue
                )
            else:
                self.radial_fn = jnSphericalBesselBasis(
                    cutoff, degree, num_basis, trainable, max_eigenvalue=max_eigenvalue
                )
            (num_basis,) = self.radial_fn.widths
        elif radial_basis == "gaussian":
            if max_eigenvalue is not None:
                raise ValueError(
                    "Gaussian basis functions do not have a max_eigenvalue."
                )
            if num_basis is None:
                num_basis = 8
            elif type(num_basis) is not int or num_basis <= 0:
                raise ValueError("num_basis must be a positive integer.")
            self.radial_fn = GaussianBasis(
                cutoff=cutoff,
                num_basis=num_basis,
                width=gaussian_width,
            )
        else:
            raise ValueError(f"Unknown radial_basis: {radial_basis}")

        if distance_transform == "SmoothFloor":
            self.distance_transform = SmoothFloorTransform(p=polynomial_cutoff)
        elif distance_transform == "Agnesi":
            self.distance_transform = AgnesiTransform()
        elif distance_transform == "Soft":
            self.distance_transform = SoftTransform()
        elif distance_transform == "Attenuation":
            self.distance_transform = AttenuationTransform()
        else:
            self.distance_transform = None

        self.out_dim = self.num_basis = (
            num_basis if self.widths is None else sum(self.widths)
        )
        self.apply_cutoff = apply_cutoff

    @staticmethod
    def check_radial_selection(
        num_basis: int | list[int] | tuple[int, ...] | None,
        max_eigenvalue: float | None,
        radial_basis: str = "j0",
        distance_transform: str | None = None,
    ) -> None:
        """Validate the radial mode selection and distance transform."""
        if distance_transform not in (
            None,
            "Agnesi",
            "Soft",
            "SmoothFloor",
            "Attenuation",
        ):
            raise ValueError(f"Unknown distance_transform: {distance_transform!r}.")
        if distance_transform == "SmoothFloor":
            RadialBasis.check_shared_basis(radial_basis, num_basis, "SmoothFloor")
        if max_eigenvalue is None:
            return
        if num_basis is not None:
            raise ValueError("Specify only one of num_radial_basis and max_eigenvalue.")
        if (
            isinstance(max_eigenvalue, bool)
            or not isinstance(max_eigenvalue, (int, float))
            or not math.isfinite(max_eigenvalue)
            or max_eigenvalue <= 0
        ):
            raise ValueError("max_eigenvalue must be a finite positive number.")

    @staticmethod
    def check_shared_basis(
        radial_basis: str,
        num_basis: int | list[int] | tuple[int, ...] | None,
        option: str,
    ) -> None:
        """Require one radial expansion shared by all angular degrees."""
        if (
            not isinstance(radial_basis, str)
            or radial_basis in ("jn", "spb", "ejn")
            or (num_basis is not None and type(num_basis) is not int)
        ):
            raise ValueError(
                f"{option} requires one shared radial basis and a single mode count; "
                "jn, spb, ejn and per-degree counts are not supported."
            )

    @property
    def use_distance_transform(self) -> bool:
        return isinstance(
            self.distance_transform,
            (AgnesiTransform, SoftTransform, SmoothFloorTransform),
        )

    @property
    def scales_conv_weights(self) -> bool:
        return isinstance(self.distance_transform, AttenuationTransform)

    def conv_weight_scale(
        self,
        scale: torch.Tensor | None,
        edge_length: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
        dtype: torch.dtype,
        inverse: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Return the final multiplier of the generated convolution weights."""
        if not self.scales_conv_weights:
            return scale
        factor = self.distance_transform(
            edge_length, node_type, edge_index, atomic_numbers
        ).to(dtype)
        if inverse is not None:
            factor = factor.index_select(0, inverse)
        return factor if scale is None else scale * factor

    def forward(
        self,
        edge_length: torch.Tensor,
        node_type: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        apply_cutoff: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cutoff = self.cutoff_fn(edge_length)
        if isinstance(self.distance_transform, SmoothFloorTransform):
            edge_length = self.distance_transform(edge_length)
        elif self.use_distance_transform:
            edge_length = self.distance_transform(
                edge_length, node_type, edge_index, atomic_numbers
            )

        types = atomic_numbers[node_type] if self.use_atomic_numbers else node_type
        radial = self.radial_fn(edge_length, types, edge_index)

        if apply_cutoff is None:
            apply_cutoff = self.apply_cutoff
        if apply_cutoff:
            return radial * cutoff, None
        else:
            return radial, cutoff
