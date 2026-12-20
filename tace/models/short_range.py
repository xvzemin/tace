################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
from pathlib import Path

import numpy as np
import torch

from tace.utils.torch_scatter import scatter_sum

from .physical_prior import get_covalent_radii
from .radial import (
    C2PolynomialCutoff,
    C3PolynomialCutoff,
    CosineCutoff,
    MollifierCutoff,
)

ZBL_SCREENING = {
    None: (0.3, 0.4543, 0.1818, 0.5099, 0.2802, 0.02817, 3.2, 0.9423, 0.4028, 0.2016),
    "lammps": (
        0.23,
        0.88534,
        0.18175,
        0.50986,
        0.28022,
        0.028171,
        3.1998,
        0.94229,
        0.4029,
        0.20162,
    ),
}


def exponential_remainder(y, endpoint, exponential, order):
    """Evaluate the screened Taylor remainder without cancellation near zero."""
    small = y <= 1
    z = torch.where(small, y, 0.0)
    degree = 12 if y.dtype == torch.float32 else 18
    tail = 1 / math.factorial(degree)
    for k in range(degree - 1, order, -1):
        tail = 1 / math.factorial(k) + z * tail
    polynomial = 1 + y * (1 + y * (0.5 + y / 6)) if order == 3 else 1 + y * (1 + y / 2)
    power = z.square().square() if order == 3 else z.pow(3)
    return torch.where(
        small, endpoint * power * tail, exponential - endpoint * polynomial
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
    """Compute screened Ziegler–Biersack–Littmark repulsion.

    Parameters
    ----------
    cutoff_fn : str
        Radial envelope or Taylor cutoff, ``c2taylor`` or ``c3taylor``.
    trainable : bool
        Learn the screening-length exponent and prefactor.
    p : int
        Power of the polynomial envelope.
    type : str or None
        Screening coefficients, ``None`` for TACE or ``"lammps"``.
    covalent_radii : dict, optional
        Radius table and scale for the pair cutoff.

    Examples
    --------
    >>> ZBLBasis("c3taylor", type="lammps").a_exp.item()
    0.23
    """

    p: torch.Tensor
    geometry_precision = True

    taylor_order = 0

    def __init__(
        self,
        cutoff_fn: str,
        trainable: bool = False,
        p: int = 5,
        type: str | None = None,
        covalent_radii: dict | None = None,
    ):
        super().__init__()
        values = self.screening_initialization(type)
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
    def screening_initialization(type):
        if type not in tuple(ZBL_SCREENING):
            raise ValueError("short_range.zbl.type must be null or 'lammps'.")
        return ZBL_SCREENING[type]

    def taylor_potential(self, distance, cutoff, screening_length):
        order = self.taylor_order
        rates = self.decay_rates / screening_length
        gap = torch.where(distance < cutoff, (cutoff - distance) / cutoff, 0.0)
        endpoint = torch.exp(-rates * cutoff)
        y = rates * cutoff * gap
        remainder = exponential_remainder(
            y, endpoint, torch.exp(-rates * distance), order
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


class NLHBasis(torch.nn.Module):
    """Compute fixed, pair-specific Nordlund–Lehtola–Hobler repulsion.

    Parameters
    ----------
    atomic_numbers : sequence of int
        Atomic numbers in node-type order.
    cutoff : float
        Graph cutoff in angstroms, larger than all pair cutoffs.
    type : str
        Coefficient table, ``"dpa4.5"``.
    covalent_radii : dict, optional
        Radius table and scale for the cubic Taylor cutoff.

    Examples
    --------
    >>> import torch
    >>> nlh = NLHBasis([6, 8], 6.0, covalent_radii={"type": "pyykko", "scale": 1.1})
    >>> edges = torch.tensor([[0, 1], [1, 0]])
    >>> nlh(torch.full((2, 1), 0.5), torch.tensor([0, 1]), edges).shape
    torch.Size([2])
    """

    geometry_precision = True

    def __init__(
        self,
        atomic_numbers,
        cutoff: float,
        type: str = "dpa4.5",
        covalent_radii: dict | None = None,
    ):
        super().__init__()
        if type != "dpa4.5":
            raise ValueError("short_range.nlh.type must be 'dpa4.5'.")
        numbers = np.asarray(atomic_numbers, dtype=np.int64)
        radii = get_covalent_radii(**(covalent_radii or {}))
        if np.any((numbers < 1) | (numbers >= len(radii))):
            raise ValueError("NLH requires atomic numbers between 1 and 118.")
        radius = np.add.outer(radii[numbers], radii[numbers])[..., None]
        if radius.max() >= cutoff:
            raise ValueError(
                f"NLH requires a graph cutoff greater than {radius.max():.8g} Å."
            )

        # DeePMD-kit v3.2.1, nlh_coefficients.npz. The table includes attribution.
        with np.load(Path(__file__).with_name("nlh.npz")) as data:
            i, j = data["pairs"].astype(np.int64).T
            index = np.empty((len(radii), len(radii)), dtype=np.int64)
            index[i, j] = index[j, i] = np.arange(len(i))
            rows = index[np.ix_(numbers, numbers)]
            amplitudes = (
                14.3996
                * np.multiply.outer(numbers, numbers)[..., None]
                * data["a"][rows]
            )
            rates = data["b"][rows]

        y = rates * radius
        endpoint = amplitudes * np.exp(-y)
        cubic = 1 + y * (1 + y * (0.5 + y / 6))
        boundary = (endpoint * cubic).sum(-1, keepdims=True) * (1 / radius) ** 4
        pairs = np.concatenate((radius, amplitudes, rates, endpoint, boundary), axis=-1)
        self.register_buffer("pairs", torch.from_numpy(pairs), persistent=False)

    def forward(self, edge_length, node_type, edge_index):
        """Return per-atom energies in eV for a directed neighbor list.

        Parameters
        ----------
        edge_length : torch.Tensor
            Physical distances in angstroms, shape ``(edges, 1)``.
        node_type : torch.Tensor
            Element indices, shape ``(atoms,)``.
        edge_index : torch.Tensor
            Source and target indices, shape ``(2, edges)``.

        Returns
        -------
        torch.Tensor
            Energies of shape ``(atoms,)``, including half of each pair energy.
        """
        source, target = edge_index
        pairs = self.pairs[node_type[source], node_type[target]]
        radius, amplitudes, rates, endpoint, boundary = pairs.split(
            (1, 4, 4, 4, 1), dim=-1
        )
        distance = edge_length.reshape(-1, 1).to(pairs.dtype)
        r = torch.hypot(distance, torch.full_like(distance, 1e-10))
        gap = (radius - r).clamp_min(0)
        remainder = exponential_remainder(
            rates * gap, endpoint, amplitudes * torch.exp(-rates * r), 3
        )
        energy = (
            boundary * gap.square().square() + remainder.sum(-1, keepdim=True)
        ) / r
        return scatter_sum(
            (0.5 * energy.squeeze(-1)).double(),
            target,
            dim=0,
            dim_size=node_type.size(0),
        )
