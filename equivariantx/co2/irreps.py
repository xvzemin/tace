"""Representation metadata for two-dimensional Cartesian tensors."""

from collections import namedtuple
from typing import NamedTuple

import torch

from equivariantx import o2

from ..ops.precision import validate_precision
from ..utils.layout import check_layout, repeated_matrix


class Irrep(o2.Irrep):
    """An O(2) irrep in symmetric traceless Cartesian storage.

    Parameters
    ----------
    m : int, str, tuple or Irrep
        Order, representation name, or existing representation.
    p : {-1, 0, 1}, optional
        Reflection parity. Positive orders use zero.
    t : {-1, 1}, optional
        Time-reversal parity. Defaults to one.

    Notes
    -----
    ``dim`` is the storage size ``2**m``. The irreducible subspace has
    dimension one at order zero and two at every positive order.

    Examples
    --------
    >>> from equivariantx import co2
    >>> co2.Irrep("2m").dim
    4
    """

    @property
    def dim(self):
        """Number of Cartesian entries."""
        return 2**self.m

    @property
    def circular_dim(self):
        """Dimension of the irreducible subspace."""
        return 1 if self.m == 0 else 2

    def circular(self):
        """Return the same labels in compact O(2) metadata."""
        return o2.Irrep(self.m, self.p, self.t)

    def __mul__(self, other):
        return tuple(Irrep(ir) for ir in self.circular() * Irrep(other).circular())

    def __rmul__(self, mul):
        return Irreps([(mul, self)])

    def __add__(self, other):
        return Irreps(self) + Irreps(other)

    def D_from_matrix(self, matrix, time_reversal=False):
        """Return Cartesian matrices for FP32/FP64 (..., 2, 2) orthogonal inputs."""
        validate_precision((matrix,))
        if matrix.shape[-2:] != (2, 2):
            raise ValueError("An O(2) matrix must have trailing shape (2, 2).")
        value = matrix.new_ones((*matrix.shape[:-2], 1, 1))
        for _ in range(self.m):
            value = torch.einsum("...ab,...cd->...acbd", value, matrix)
            value = value.flatten(-4, -3).flatten(-2)
        if self.is_reflection_odd_scalar():
            value = value * torch.linalg.det(matrix)[..., None, None]
        return value * self.t if time_reversal else value

    def D_from_angle(
        self, angle, reflected=False, time_reversal=False, *, dtype=None, device=None
    ):
        """Return S**reflected R(angle), including optional time reversal."""
        matrix = o2.Irrep("1m").D_from_angle(
            angle, reflected, dtype=dtype, device=device
        )
        return self.D_from_matrix(matrix, time_reversal)


class _MulIr(NamedTuple):
    mul: int
    ir: Irrep

    @property
    def dim(self):
        return self.mul * self.ir.dim

    def __repr__(self):
        return f"{self.mul}x{self.ir}"


class Irreps(tuple):
    """Direct sum of Cartesian O(2) irreps.

    Parameters
    ----------
    irreps : str, Irrep or iterable, optional
        Representation string or (multiplicity, irrep) entries. Compact
        O(2) metadata is accepted and converted without regrouping.

    Examples
    --------
    >>> from equivariantx import co2
    >>> irreps = co2.Irreps("2x0e + 1x2m")
    >>> irreps.dim
    6
    """

    def __new__(cls, irreps=None):
        if isinstance(irreps, (str, o2.Irreps, o2.Irrep)) or irreps is None:
            entries = o2.Irreps(irreps)
        else:
            entries = [
                (1, item) if isinstance(item, (str, o2.Irrep)) else item
                for item in irreps
            ]
        result = []
        for mul, ir in entries:
            if not isinstance(mul, int) or mul < 0:
                raise ValueError("Multiplicities must be non-negative integers.")
            result.append(_MulIr(mul, Irrep(ir)))
        return tuple.__new__(cls, result)

    def __repr__(self):
        return "+".join(map(repr, self))

    def __getitem__(self, item):
        value = tuple.__getitem__(self, item)
        return Irreps(value) if isinstance(item, slice) else value

    def __add__(self, other):
        return Irreps(tuple(self) + tuple(Irreps(other)))

    def __radd__(self, other):
        return self if other == 0 else Irreps(other) + self

    def __mul__(self, mul):
        return Irreps(tuple(self) * mul)

    __rmul__ = __mul__

    def __contains__(self, ir):
        return any(item.ir == Irrep(ir) for item in self)

    @property
    def dim(self):
        """Total number of Cartesian entries."""
        return sum(item.dim for item in self)

    @property
    def num_irreps(self):
        """Total multiplicity."""
        return sum(mul for mul, _ in self)

    @property
    def mmax(self):
        """Maximum order, or -1 for an empty representation."""
        return max((ir.m for _, ir in self), default=-1)

    def circular(self):
        """Return compact O(2) metadata in ir_mul layout."""
        return o2.Irreps([(mul, ir.circular()) for mul, ir in self])

    def slices(self):
        """Return one Cartesian feature slice per entry."""
        result, offset = [], 0
        for item in self:
            result.append(slice(offset, offset + item.dim))
            offset += item.dim
        return result

    def simplify(self):
        """Combine adjacent entries carrying the same irrep."""
        return Irreps(self.circular().simplify())

    def sort(self):
        """Return sorted irreps, the entry permutation, and its inverse."""
        result = self.circular().sort()
        return namedtuple("sort", "irreps p inv")(
            Irreps(result.irreps), result.p, result.inv
        )

    def regroup(self):
        """Sort entries and combine identical irreps."""
        return self.sort().irreps.simplify()

    def remove_zero_multiplicities(self):
        """Remove entries with zero channels without regrouping."""
        return Irreps([entry for entry in self if entry.mul])

    def count(self, ir):
        """Return the total multiplicity of an irrep."""
        return sum(mul for mul, item in self if item == Irrep(ir))

    def index(self, ir):
        """Return the first entry containing an irrep."""
        for i, (_, item) in enumerate(self):
            if item == Irrep(ir):
                return i
        raise ValueError(f"{ir} is not in {self}.")

    def filter(self, keep=None, *, drop=None, mmax=None):
        """Select entries by irrep, predicate, or maximum order."""
        if sum(arg is not None for arg in (keep, drop, mmax)) > 1:
            raise ValueError("Specify only one of keep, drop, or mmax.")
        result = []
        for item in self:
            if mmax is not None and item.ir.m > mmax:
                continue
            if keep is not None and not (
                keep(item) if callable(keep) else item.ir in Irreps(keep)
            ):
                continue
            if drop is not None and (
                drop(item) if callable(drop) else item.ir in Irreps(drop)
            ):
                continue
            result.append(item)
        return Irreps(result)

    def randn(
        self,
        *size,
        normalization="component",
        requires_grad=False,
        layout="mul_ir",
        dtype=None,
        device=None,
    ):
        """Sample STF features; -1 selects the representation axis."""
        from .basis import path_matrix

        check_layout(layout)
        compact = self.circular().randn(
            *size, normalization=normalization, dtype=dtype, device=device
        )
        axis = size.index(-1)
        compact = compact.movedim(axis, -1)
        values = []
        for (mul, ir), section in zip(self, self.circular().slices()):
            x = compact[..., section].reshape(*compact.shape[:-1], ir.circular_dim, mul)
            block = x.transpose(-1, -2) @ path_matrix(ir.m).to(x).T
            values.append(
                (block if layout == "mul_ir" else block.transpose(-1, -2)).flatten(-2)
            )
        value = torch.cat(values, -1) if values else compact
        return value.movedim(-1, axis).detach().requires_grad_(requires_grad)

    def D_from_matrix(self, matrix, time_reversal=False, *, layout="mul_ir"):
        """Return the direct-sum matrix in the selected feature layout."""
        check_layout(layout)
        validate_precision((matrix,))
        if matrix.shape[-2:] != (2, 2):
            raise ValueError("An O(2) matrix must have trailing shape (2, 2).")
        result = matrix.new_zeros((*matrix.shape[:-2], self.dim, self.dim))
        for (mul, ir), section in zip(self, self.slices()):
            result[..., section, section] = repeated_matrix(
                ir.D_from_matrix(matrix, time_reversal), mul, layout
            )
        return result

    def D_from_angle(
        self,
        angle,
        reflected=False,
        time_reversal=False,
        *,
        dtype=None,
        device=None,
        layout="mul_ir",
    ):
        """Return the direct sum of rotation and reflection matrices."""
        matrix = o2.Irrep("1m").D_from_angle(
            angle, reflected, dtype=dtype, device=device
        )
        return self.D_from_matrix(matrix, time_reversal, layout=layout)
