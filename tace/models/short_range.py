################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
from numbers import Real

import torch

from tace.utils.torch_scatter import scatter_sum

from .physical_prior import get_covalent_radii
from .radial import (
    C2PolynomialCutoff,
    C3PolynomialCutoff,
    CosineCutoff,
    MollifierCutoff,
)


class Attenuation(torch.nn.Module):
    """Compute a short-range attenuation factor for each edge.

    Parameters
    ----------
    covalent_radii : dict, optional
        Radius table and scale used to normalize pair distances.

    Examples
    --------
    >>> import torch
    >>> from tace.models.short_range import Attenuation
    >>> attenuation = Attenuation()
    >>> types, numbers = torch.tensor([0, 0]), torch.tensor([6])
    >>> edges = torch.tensor([[0], [1]])
    >>> attenuation(torch.tensor([[1.0]]), types, edges, numbers).shape
    torch.Size([1, 1])
    """

    geometry_precision = True

    def __init__(self, covalent_radii: dict | None = None) -> None:
        super().__init__()
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                get_covalent_radii(**(covalent_radii or {})), dtype=torch.float64
            ),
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
        """Evaluate the dimensionless factor at the physical distance.

        Parameters
        ----------
        edge_length : torch.Tensor
            Distances in angstroms, shape ``(edges, 1)``.
        node_type : torch.Tensor
            Element indices, shape ``(atoms,)``.
        edge_index : torch.Tensor
            Source and target indices, shape ``(2, edges)``.
        atomic_numbers : torch.Tensor
            Atomic numbers indexed by element, shape ``(elements,)``.

        Returns
        -------
        torch.Tensor
            Multipliers of shape ``(edges, 1)`` shared by all paths and channels.
        """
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
        shift = torch.where(t < 1, torch.maximum(p, q), 0.0)
        numerator = a * t.pow(shift)
        log_t = t.log()
        value = numerator / (
            numerator + ((shift - p) * log_t).exp() + ((shift - q) * log_t).exp()
        )
        return torch.where(positive, value, 0.0)


class ZBLBasis(torch.nn.Module):
    """See https://www.srim.org/SRIM%20Book%20%28Review%20Pages%29.htm."""

    p: torch.Tensor
    geometry_precision = True

    taylor_order = 0

    def __init__(
        self,
        cutoff_fn: str,
        trainable: bool = False,
        p: int = 5,
        screening: list[float] | None = None,
        covalent_radii: dict | None = None,
    ):
        super().__init__()
        values = self.screening_initialization(screening)
        a_exp, a_prefactor = values[:2]
        self.register_buffer(
            "c",
            torch.tensor(values[2:6], dtype=torch.float64),
        )
        self.register_buffer(
            "decay_rates",
            torch.tensor(values[6:], dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        self.polynomial_power = int(p)
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                get_covalent_radii(**(covalent_radii or {})),
                dtype=torch.float64,
            ),
        )
        self.trainable = trainable
        if trainable:
            self.a_exp = torch.nn.Parameter(torch.tensor(a_exp, dtype=torch.float64))
            self.a_prefactor = torch.nn.Parameter(
                torch.tensor(a_prefactor, dtype=torch.float64)
            )
        else:
            self.register_buffer("a_exp", torch.tensor(a_exp, dtype=torch.float64))
            self.register_buffer(
                "a_prefactor", torch.tensor(a_prefactor, dtype=torch.float64)
            )

        self.is_polynomial_cutoff = False
        if cutoff_fn in ("c2taylor", "c3taylor"):
            self.taylor_order = int(cutoff_fn[1])
            self.cutoff_fn = cutoff_fn
        elif cutoff_fn == "mollifier":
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
        if self.taylor_order:
            v_edges = 0.5 * 14.3996 * Z_u * Z_v * self.taylor_potential(x, r_max, a)
        else:
            r_over_a = x / a
            phi = (
                self.c[0] * torch.exp(-self.decay_rates[0] * r_over_a)
                + self.c[1] * torch.exp(-self.decay_rates[1] * r_over_a)
                + self.c[2] * torch.exp(-self.decay_rates[2] * r_over_a)
                + self.c[3] * torch.exp(-self.decay_rates[3] * r_over_a)
            )
            v_edges = (14.3996 * Z_u * Z_v) / x * phi
            if self.is_polynomial_cutoff:
                envelope = self.cutoff_fn(x, r_max, self.polynomial_power)
            else:
                envelope = self.cutoff_fn(x, r_max)
            v_edges = 0.5 * v_edges * envelope
        V_ZBL = scatter_sum(v_edges, target, dim=0, dim_size=node_type.size(0))
        return V_ZBL.squeeze(-1)

    @staticmethod
    def screening_initialization(screening):
        if screening is None:
            return (
                0.3,
                0.4543,
                0.1818,
                0.5099,
                0.2802,
                0.02817,
                3.2,
                0.9423,
                0.4028,
                0.2016,
            )
        if (
            not isinstance(screening, (list, tuple))
            or len(screening) != 10
            or any(
                isinstance(v, bool)
                or not isinstance(v, Real)
                or not math.isfinite(v)
                or v <= 0
                for v in screening
            )
        ):
            raise ValueError(
                "zbl.screening must be null or ten positive finite values: "
                "[a_exp, a_prefactor, c1, c2, c3, c4, b1, b2, b3, b4]."
            )
        return tuple(float(v) for v in screening)

    def taylor_potential(self, distance, cutoff, screening_length):
        order = self.taylor_order
        rates = self.decay_rates / screening_length
        gap = torch.where(distance < cutoff, (cutoff - distance) / cutoff, 0.0)
        endpoint = torch.exp(-rates * cutoff)
        y = rates * cutoff * gap
        small = y <= 1
        z = torch.where(small, y, 0.0)
        tail = 1 / math.factorial(18)
        for k in range(17, order, -1):
            tail = 1 / math.factorial(k) + z * tail
        polynomial = sum(y**k / math.factorial(k) for k in range(order + 1))
        remainder = torch.where(
            small,
            endpoint * z.pow(order + 1) * tail,
            torch.exp(-rates * distance) - endpoint * polynomial,
        )
        boundary = sum(
            (rates * cutoff) ** k / math.factorial(k) for k in range(order + 1)
        )
        value = (self.c * (remainder + endpoint * boundary * gap.pow(order + 1))).sum(
            -1, keepdim=True
        ) / distance
        return torch.where(distance < cutoff, value, 0.0)

    def __repr__(self):
        return f"{self.__class__.__name__}(trainable={self.trainable})"
