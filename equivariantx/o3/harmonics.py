"""Real spherical and solid harmonics."""

import math

import torch
from e3nn.o3 import Irrep, Irreps

from ..ops import resolve_backend
from ..ops.precision import validate_precision
from ..ops.torch.o3.harmonics import solid_polynomials
from ..utils.layout import check_layout


def harmonic_irreps(lmax, p=-1, time_reversal=1):
    """Return the output representation of a vector's harmonic expansion.

    Parameters
    ----------
    lmax : int
        Largest degree, inclusive.
    p : {-1, 1}, optional
        Spatial parity of the input vector.
    time_reversal : {-1, 1}, optional
        Time parity for representations with time-reversal labels.

    Returns
    -------
    Irreps
        One copy of each degree from zero through lmax.

    Examples
    --------
    >>> from equivariantx import o3
    >>> o3.harmonic_irreps(3).dim
    16
    """
    return Irreps([(1, vector_irrep(l, p, time_reversal)) for l in range(lmax + 1)])


def vector_irrep(l, p, t):
    if hasattr(Irrep("1o"), "t"):
        return Irrep(l, p**l, t**l)
    return Irrep(l, p**l)


def harmonic_spec(irreps_out, irreps_in):
    if isinstance(irreps_out, str):
        irreps_out = Irreps(irreps_out)
    if isinstance(irreps_out, Irreps):
        if irreps_in is None:
            for _, ir in irreps_out:
                if ir.l % 2:
                    irreps_in = [(1, vector_irrep(1, ir.p, getattr(ir, "t", 1)))]
                    break
        degrees = tuple(ir.l for mul, ir in irreps_out for _ in range(mul))
    else:
        degrees = (irreps_out,) if isinstance(irreps_out, int) else tuple(irreps_out)
    if not degrees or any(not isinstance(l, int) or l < 0 for l in degrees):
        raise ValueError("Expected one or more non-negative integer degrees.")
    inputs = Irreps("1o" if irreps_in is None else irreps_in)
    if len(inputs) != 1 or inputs[0].mul != 1 or inputs[0].ir.l != 1:
        raise ValueError("irreps_in must contain exactly one l=1 vector.")
    vector = inputs[0].ir
    t = getattr(vector, "t", 1)
    output = Irreps([(1, vector_irrep(l, vector.p, t)) for l in degrees]).simplify()
    if isinstance(irreps_out, Irreps) and output != irreps_out.simplify():
        raise ValueError("Inconsistent spatial or time-reversal parity for harmonics.")
    return inputs, output, degrees


def evaluate(x, degrees, normalization, backend, evaluator=solid_polynomials):
    if x.ndim == 0 or x.size(-1) != 3:
        raise ValueError("Harmonics require vectors of shape (..., 3).")
    validate_precision((x,))
    lmax = max(degrees)
    if (
        backend == "cuda"
        and x.is_cuda
        and 0 < lmax <= 6
        and evaluator is solid_polynomials
    ):
        from ..ops.cuda.o3.harmonics import solid_polynomials as cuda_polynomials

        evaluator = cuda_polynomials
    values = evaluator(lmax, x)
    if normalization == "norm":
        return torch.cat(
            [values[..., l * l : (l + 1) ** 2] / math.sqrt(2 * l + 1) for l in degrees],
            -1,
        )
    if degrees != tuple(range(lmax + 1)):
        values = torch.cat([values[..., l * l : (l + 1) ** 2] for l in degrees], -1)
    if normalization == "integral":
        return values / math.sqrt(4 * math.pi)
    if normalization != "component":
        raise ValueError("normalization must be integral, component or norm.")
    return values


class SphericalHarmonics(torch.nn.Module):
    """Evaluate real spherical harmonics of three-dimensional vectors.

    Parameters
    ----------
    irreps_out : int, sequence of int, str or Irreps
        Requested degrees in output order, including repeated entries.
    normalize : bool, optional
        Normalize the input vectors. False evaluates homogeneous polynomials.
    normalization : {"integral", "component", "norm"}, optional
        Unit surface integral of each squared component, unit mean square
        per component, or unit norm per degree on the sphere.
    irreps_in : str or Irreps, optional
        One polar or axial vector, optionally with time parity.
    backend : {None, "torch", "cuda"}, optional
        Execution provider. CPU tensors use PyTorch.
    layout : {"mul_ir", "ir_mul"}, optional
        Component order within repeated output blocks.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o3
    >>> o3.SphericalHarmonics([0, 1, 2])(torch.randn(4, 3)).shape
    torch.Size([4, 9])
    """

    def __init__(
        self,
        irreps_out,
        normalize=True,
        normalization="integral",
        irreps_in=None,
        *,
        backend=None,
        layout="mul_ir",
    ):
        super().__init__()
        self.backend = resolve_backend(backend)
        self.layout = check_layout(layout)
        if normalization not in ("integral", "component", "norm"):
            raise ValueError("normalization must be integral, component or norm.")
        self.normalize = normalize
        self.normalization = normalization
        self.irreps_in, self.irreps_out, self.degrees = harmonic_spec(
            irreps_out, irreps_in
        )
        self.lmax = max(self.degrees)
        self.sph_func = solid_polynomials
        self.blocks = tuple((mul, ir.dim) for mul, ir in self.irreps_out)
        self.transpose = layout == "ir_mul" and any(
            mul > 1 and dim > 1 for mul, dim in self.blocks
        )

    def forward(self, x):
        """Evaluate the requested harmonic blocks.

        Parameters
        ----------
        x : torch.Tensor
            Input vectors of shape (..., 3).

        Returns
        -------
        torch.Tensor
            Harmonics of shape (..., irreps_out.dim).
        """
        if self.normalize:
            x = torch.nn.functional.normalize(x, dim=-1)
        values = evaluate(
            x, self.degrees, self.normalization, self.backend, self.sph_func
        )
        if self.transpose:
            blocks = values.split([m * d for m, d in self.blocks], dim=-1)
            values = torch.cat(
                [
                    v.unflatten(-1, (m, d)).transpose(-1, -2).flatten(-2)
                    for v, (m, d) in zip(blocks, self.blocks)
                ],
                -1,
            )
        return values


class RegularSolidHarmonics(SphericalHarmonics):
    r"""Evaluate :math:`\mathcal S_l(x)=|x|^lY_l(\hat x)` as a polynomial.

    Parameters
    ----------
    irreps_out : int, sequence of int, str or Irreps
        Output degrees in the requested order.
    normalization : {"integral", "component", "norm"}, optional
        Normalization on the unit sphere.
    irreps_in : str or Irreps, optional
        Vector representation, including spatial and time parity.
    backend : {None, "torch", "cuda"}, optional
        Execution provider.
    layout : {"mul_ir", "ir_mul"}, optional
        Component order within repeated output blocks.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o3
    >>> o3.RegularSolidHarmonics(1, "norm")(torch.tensor([2., 0., 0.]))
    tensor([2., 0., 0.])
    """

    def __init__(
        self,
        irreps_out,
        normalization="integral",
        irreps_in=None,
        *,
        backend=None,
        layout="mul_ir",
    ):
        super().__init__(
            irreps_out, False, normalization, irreps_in, backend=backend, layout=layout
        )


class IrregularSolidHarmonics(RegularSolidHarmonics):
    r"""Evaluate :math:`\mathcal S_l(x)/(|x|^2+a^2)^{l+1/2}`.

    Parameters
    ----------
    irreps_out : int, sequence of int, str or Irreps
        Output degrees in the requested order.
    normalization : {"integral", "component", "norm"}, optional
        Angular normalization.
    irreps_in : str or Irreps, optional
        Vector representation, including spatial and time parity.
    softening : float, optional
        Radius :math:`a` in the input units. Zero requires nonzero displacements.
    backend : {None, "torch", "cuda"}, optional
        Execution provider.
    layout : {"mul_ir", "ir_mul"}, optional
        Component order within repeated output blocks.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o3
    >>> o3.IrregularSolidHarmonics(0, "norm")(torch.tensor([2., 0., 0.]))
    tensor([0.5000])
    """

    def __init__(
        self,
        irreps_out,
        normalization="integral",
        irreps_in=None,
        *,
        softening=0.0,
        backend=None,
        layout="mul_ir",
    ):
        super().__init__(
            irreps_out,
            normalization,
            irreps_in,
            backend=backend,
            layout=layout,
        )
        if not math.isfinite(softening) or softening < 0:
            raise ValueError("softening must be finite and non-negative.")
        self.softening = float(softening)

    def forward(self, x):
        """Evaluate irregular solid harmonics on vectors of shape (..., 3)."""
        inverse = torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + self.softening**2)
        return super().forward(x * inverse.square()) * inverse


class RegularMultipoleBasis(RegularSolidHarmonics):
    r"""Evaluate :math:`|x|^{2s}\mathcal S_l(x)` for :math:`l+2s\leq l_{\max}`.

    Parameters
    ----------
    lmax : int
        Maximum total order. Blocks are ordered by trace index :math:`s`,
        angular degree :math:`l` and component.
    traces : bool, optional
        Include positive trace orders. False gives regular solid harmonics.
    normalization : {"norm", "integral", "component"}, optional
        Angular normalization. The default gives unit norm on the sphere.
    backend : {None, "torch", "cuda"}, optional
        Harmonic evaluation backend.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.o3 import RegularMultipoleBasis
    >>> basis = RegularMultipoleBasis(2)
    >>> basis.orders
    ((0, 0), (1, 0), (2, 0), (0, 1))
    >>> basis(torch.zeros(4, 3)).shape
    torch.Size([4, 10])
    """

    def __init__(self, lmax, *, traces=True, normalization="norm", backend=None):
        if type(lmax) is not int or lmax < 0:
            raise ValueError("lmax must be a non-negative integer.")
        self.orders = tuple(
            (l, s)
            for s in range(lmax // 2 + 1 if traces else 1)
            for l in range(lmax - 2 * s + 1)
        )
        super().__init__([l for l, s in self.orders], normalization, backend=backend)

    def forward(self, x):
        """Return basis values of shape (..., irreps_out.dim) for vectors (..., 3)."""
        values = super().forward(x)
        if len(self.orders) == self.lmax + 1:
            return values
        r2 = x.square().sum(-1, keepdim=True)
        sizes = [(self.lmax + 1 - 2 * s) ** 2 for l, s in self.orders if l == 0]
        return torch.cat(
            [part * r2.pow(s) for s, part in enumerate(values.split(sizes, -1))], -1
        )


class IrregularMultipoleBasis(RegularMultipoleBasis):
    r"""Evaluate :math:`Y_l(\hat x)/|x|^{p+l+2s}` in regular multipole order.

    Parameters
    ----------
    lmax : int
        Maximum total order :math:`l+2s`. For :math:`p=1` only :math:`s=0` survives.
    power : float
        Positive inverse power :math:`p`.
    alpha : float or None, optional
        If set, multiply by the lower regularized gamma function
        :math:`P(p/2+l+s,\alpha^2 |x|^2)` including the analytic limit at zero.
        The default requires nonzero vectors.
    normalization : {"norm", "integral", "component"}, optional
        Angular normalization. With "norm", ``coefficients`` gives the
        Legendre coefficient of each block, not included in the output.
    backend : {None, "torch", "cuda"}, optional
        Harmonic evaluation backend.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.o3 import IrregularMultipoleBasis
    >>> IrregularMultipoleBasis(0, 6)(torch.tensor([[2., 0., 0.]])).item()
    0.015625
    """

    def __init__(self, lmax, power, *, alpha=None, normalization="norm", backend=None):
        if not math.isfinite(power) or power <= 0:
            raise ValueError("power must be positive and finite.")
        if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
            raise ValueError("alpha must be positive and finite.")
        super().__init__(
            lmax, traces=power != 1, normalization=normalization, backend=backend
        )
        self.power, self.alpha = float(power), alpha
        self.exponents = tuple(power / 2 + l + s for l, s in self.orders)
        self.register_buffer(
            "powers",
            torch.tensor(self.exponents, dtype=torch.float64),
            persistent=False,
        )
        self.coefficients = tuple(
            (2 * l + 1)
            * math.prod((power + 2 * i) / (3 + 2 * i) for i in range(l + s))
            * math.prod((power - 1 + 2 * i) / (2 + 2 * i) for i in range(s))
            for l, s in self.orders
        )

    def forward(self, x):
        """Return basis values of shape (..., irreps_out.dim) for vectors (..., 3)."""
        solid = RegularSolidHarmonics.forward(self, x)
        r2 = x.square().sum(-1, keepdim=True)
        a = self.powers.to(x)
        if self.alpha is None:
            radial = r2.pow(-a)
        else:
            z = self.alpha**2 * r2
            # P(a,z)/z**a is analytic at zero. Keep both autograd branches finite.
            small = z < 0.25
            t = torch.where(small, z, 0.0)
            series = torch.ones_like(a)
            for k in range(12, 0, -1):
                series = 1 + series * t / (a + k)
            inside = (
                series * (2 * math.log(self.alpha) * a - torch.lgamma(1 + a) - t).exp()
            )
            safe = torch.where(small, 1.0, r2)
            outside = torch.special.gammainc(a, self.alpha**2 * safe) * safe.pow(-a)
            radial = torch.where(small, inside, outside)
        return torch.cat(
            [
                block * factor
                for block, factor in zip(
                    solid.split([2 * l + 1 for l, s in self.orders], -1),
                    radial.split(1, -1),
                    strict=True,
                )
            ],
            -1,
        )


def spherical_harmonics(
    l, x, normalize=True, normalization="integral", *, backend=None
):
    """Evaluate real harmonics in the requested degree order.

    Parameters
    ----------
    l : int, sequence of int, str or Irreps
        Output degrees in multiplicity-first order.
    x : torch.Tensor
        Input vectors of shape (..., 3).
    normalize : bool, optional
        Normalize vectors before evaluation.
    normalization : {"integral", "component", "norm"}, optional
        Angular normalization.
    backend : {None, "torch", "cuda"}, optional
        Execution provider.

    Returns
    -------
    torch.Tensor
        Concatenated blocks of width 2l + 1 per degree.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o3
    >>> o3.spherical_harmonics([0, 1], torch.randn(5, 3)).shape
    torch.Size([5, 4])
    """
    if isinstance(l, (str, Irreps)):
        degrees = harmonic_spec(l, None)[2]
    else:
        degrees = (l,) if isinstance(l, int) else tuple(l)
        if not degrees or any(degree < 0 for degree in degrees):
            raise ValueError("Expected one or more non-negative integer degrees.")
    if normalize:
        x = torch.nn.functional.normalize(x, dim=-1)
    return evaluate(x, degrees, normalization, resolve_backend(backend))
