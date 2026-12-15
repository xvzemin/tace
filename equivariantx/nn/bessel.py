"""Real spherical Bessel functions and radial modes."""

import math
from functools import lru_cache

import numpy as np
import torch


def compute_jn_zeros(n: int, k: int) -> np.ndarray:
    """Return the first ``k`` positive zeros of the spherical Bessel function."""
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a nonnegative integer.")
    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if n == 0:
        return np.arange(1, k + 1, dtype=np.float64) * math.pi

    # The first zero exceeds n, and consecutive positive zeros are more than pi apart.
    from scipy.optimize import brentq
    from scipy.special import spherical_jn

    zeros = []
    left = float(n)
    value = spherical_jn(n, left)
    while len(zeros) < k:
        right = left + math.pi
        next_value = spherical_jn(n, right)
        if value * next_value < 0 or next_value == 0:
            zeros.append(brentq(lambda x: spherical_jn(n, x), left, right, xtol=1e-14))
        left, value = right, next_value
    return np.array(zeros, dtype=np.float64)


def low_order_coefficients(n: int, derivative: int) -> tuple:
    """Coefficients of sine and cosine in inverse powers of the argument."""
    sine, cosine = [0] * (n + 2), [0] * (n + 2)
    for k in range(n + 1):
        phase = (k - n) % 4
        a = math.factorial(n + k) // (2**k * math.factorial(k) * math.factorial(n - k))
        (sine, cosine)[phase % 2][k + 1] = a if phase < 2 else -a
    for _ in range(derivative):
        ds, dc = [-a for a in cosine] + [0], sine + [0]
        for k, (a, b) in enumerate(zip(sine, cosine)):
            ds[k + 1] -= k * a
            dc[k + 1] -= k * b
        sine, cosine = ds, dc
    if (n + derivative) % 2:
        sine, cosine = cosine, sine
    return tuple(sine[1::2]), tuple(cosine[2::2])


def polynomial(x: torch.Tensor, coefficients: tuple):
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = value * x + coefficient
    return value


@lru_cache(maxsize=None)
def spherical_bessel_parameters(n: int, derivative: int):
    """Construct the power series and neighboring-order derivative coefficients."""
    highest = n + derivative
    limit = min(max(highest, 1), math.sqrt(8 * n + 12))
    start = max(0, (derivative - n + 1) // 2)
    power = n + 2 * start - derivative
    numerator = math.prod(range(power + 1, n + 2 * start + 1))
    denominator = (
        2**start * math.factorial(start) * math.prod(range(1, 2 * n + 2 * start + 2, 2))
    )
    scale = (
        math.exp((math.log(denominator) - math.log(numerator)) / power)
        if power
        else 1.0
    )
    amplitude = (-1) ** start * (1.0 if power else numerator / denominator)
    coefficients = [1.0]
    term = 1.0
    k = start
    while True:
        degree = n + 2 * k
        ratio = (
            -(degree + 2)
            * (degree + 1)
            / (
                2
                * (k + 1)
                * (n + degree + 3)
                * (degree + 2 - derivative)
                * (degree + 1 - derivative)
            )
        )
        term *= abs(ratio) * limit**2
        if term < 1e-18:
            break
        coefficients.append(coefficients[-1] * ratio)
        k += 1

    # j_0' = -j_1; j_n' = (n*j_{n-1} - (n+1)*j_{n+1}) / (2*n+1).
    weights = {n: 1.0}
    for _ in range(derivative):
        terms = {}
        for degree, weight in weights.items():
            if degree:
                terms.setdefault(degree - 1, []).append(
                    weight * degree / (2 * degree + 1)
                )
                weight *= (degree + 1) / (2 * degree + 1)
            terms.setdefault(degree + 1, []).append(-weight)
        weights = {degree: math.fsum(values) for degree, values in terms.items()}
    steps = highest + 32 + math.ceil(8 * highest ** (1 / 3)) if highest > limit else 0
    explicit = (
        low_order_coefficients(n, derivative) if n <= 9 and derivative <= 2 else ()
    )
    return limit, power, scale, amplitude, tuple(coefficients), weights, steps, explicit


@torch.compiler.allow_in_graph
class SphericalBesselJn(torch.autograd.Function):
    """Evaluate spherical Bessel functions with recursive analytic derivatives."""

    generate_vmap_rule = True

    @staticmethod
    def forward(
        n: int, derivative: int, x: torch.Tensor, parameters: tuple
    ) -> torch.Tensor:
        if n == 0 and derivative == 0:
            return torch.sinc(x / math.pi)
        limit, power, scale, amplitude, coefficients, weights, steps, explicit = (
            parameters[derivative]
            if derivative < len(parameters)
            else spherical_bessel_parameters(n, derivative)
        )
        absolute = x.abs()
        small = absolute <= limit
        argument = torch.where(small, x, 0.0)
        squared = argument.square()
        series = polynomial(squared, coefficients)
        if power:
            series = (argument / scale).pow(power) * series
        if amplitude != 1.0:
            series = amplitude * series

        if explicit:
            argument = torch.where(small, limit, x)
            inv = argument.reciprocal()
            y = inv.square()
            a, b = argument.sin(), argument.cos()
            if (n + derivative) % 2:
                a, b = b, a
            regular = inv * torch.addcmul(
                a * polynomial(y, explicit[0]), b, inv * polynomial(y, explicit[1])
            )
            return torch.where(small, series, regular)

        highest = n + derivative
        # Keep inactive branches finite, including at zero.
        argument = torch.where(absolute > max(highest, limit), x, max(highest, limit))
        previous = argument.sin() / argument
        result = weights.get(0, 0.0) * previous
        if highest:
            current = (previous - argument.cos()) / argument
            if 1 in weights:
                result = result + weights[1] * current
            for k in range(1, highest):
                previous, current = current, (2 * k + 1) / argument * current - previous
                if k + 1 in weights:
                    result = result + weights[k + 1] * current

        if highest > limit:
            middle = (~small) & (absolute <= highest)
            argument = torch.where(middle, x, limit)
            previous = torch.zeros_like(argument)
            value = torch.ones_like(argument)
            target = torch.zeros_like(argument)
            # Start above the turning region, whose width grows as highest**(1/3).
            for k in range(steps, 0, -1):
                previous, value = value, (2 * k + 1) / argument * value - previous
                if k - 1 in weights:
                    target = target + weights[k - 1] * value
                if k % 16 == 0 or k == 1:
                    scale = torch.maximum(value.abs(), previous.abs()).clamp_min(1.0)
                    value, previous, target = (
                        value / scale,
                        previous / scale,
                        target / scale,
                    )
            j0 = argument.sin() / argument
            j1 = (j0 - argument.cos()) / argument
            # Normalize with two orders to remain stable at zeros of either one.
            descending = (
                target
                * (j0 * value + j1 * previous)
                / (value.square() + previous.square())
            )
            result = torch.where(middle, descending, result)
        return torch.where(small, series, result)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.n, ctx.derivative, x, ctx.parameters = inputs
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)

    @staticmethod
    def backward(ctx, gradient):
        (x,) = ctx.saved_tensors
        derivative = SphericalBesselJn.apply(
            ctx.n, ctx.derivative + 1, x, ctx.parameters
        )
        return None, None, gradient * derivative, None

    @staticmethod
    def jvp(ctx, n_tangent, derivative_tangent, tangent, parameters_tangent):
        (x,) = ctx.saved_tensors
        return tangent * SphericalBesselJn.apply(
            ctx.n, ctx.derivative + 1, x, ctx.parameters
        )


def spherical_bessel_jn(
    n: int, x: torch.Tensor, *, derivative: int = 0
) -> torch.Tensor:
    """Evaluate a real spherical Bessel function of the first kind.

    Parameters
    ----------
    n : int
        Nonnegative spherical order.
    x : torch.Tensor
        Real arguments.
    derivative : int, optional
        Nonnegative derivative order with respect to ``x``.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.nn import spherical_bessel_jn
    >>> spherical_bessel_jn(1, torch.zeros(1), derivative=1)
    tensor([0.3333])
    """
    if type(n) is not int or n < 0 or type(derivative) is not int or derivative < 0:
        raise ValueError("n and derivative must be nonnegative integers.")
    return SphericalBesselJn.apply(n, derivative, x.double(), ()).to(x.dtype)


def initial_roots(cutoff, orders, num_basis, max_eigenvalue):
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite.")
    if not orders or any(type(n) is not int or n < 0 for n in orders):
        raise ValueError("order must contain nonnegative integers.")
    if num_basis is not None:
        if max_eigenvalue is not None:
            raise ValueError("Specify only one of num_basis and max_eigenvalue.")
        widths = (num_basis,) if isinstance(num_basis, int) else tuple(num_basis)
        if len(widths) != len(orders) or any(
            type(k) is not int or k <= 0 for k in widths
        ):
            raise ValueError("num_basis must contain one positive integer per order.")
        return [compute_jn_zeros(n, k) for n, k in zip(orders, widths)]
    if max_eigenvalue is None:
        max_eigenvalue = math.ceil((8 * math.pi / cutoff) ** 2)
    elif (
        isinstance(max_eigenvalue, bool)
        or not math.isfinite(max_eigenvalue)
        or max_eigenvalue <= 0
    ):
        raise ValueError("max_eigenvalue must be finite and positive.")
    upper = cutoff * math.sqrt(max_eigenvalue)
    candidates = math.floor(upper / math.pi) + 1
    roots = []
    for n in orders:
        z = compute_jn_zeros(n, candidates)
        selected = z[(z / cutoff) ** 2 <= max_eigenvalue]
        if not selected.size:
            raise ValueError(
                f"Spectral threshold leaves degree {n} empty at cutoff={cutoff:g}."
            )
        roots.append(selected)
    return roots


def normalized_mode(n, s, z, derivative, parameters, norm_series):
    """Unit-ball mode differentiated with respect to the scaled radius."""
    plan = (
        parameters[derivative]
        if derivative < len(parameters)
        else spherical_bessel_parameters(n, derivative)
    )
    limit = parameters[0][0]
    small = z.abs() <= limit
    # Integrate j_n(zs)^2 s^2 by the Lommel identity at the boundary.
    w = torch.where(small, limit, z.abs())
    a = SphericalBesselJn.apply(n, 0, w, parameters)
    b = SphericalBesselJn.apply(n + 1, 0, w, ())
    norm2 = 0.5 * (a.square() + b.square() - ((2 * n + 1) / w) * a * b)
    regular = SphericalBesselJn.apply(n, derivative, s * w, parameters) * norm2.rsqrt()
    if derivative:
        regular = regular * w.pow(derivative)

    # Cancel z**n before dividing: the normalized zero-frequency limit is finite.
    y = torch.where(small, z, 0.0).square()
    h = max(0, (derivative - n + 1) // 2)
    power = n + 2 * h - derivative
    leading = (
        (-1) ** h
        * math.prod(range(power + 1, n + 2 * h + 1))
        / (2**h * math.factorial(h) * math.prod(range(2 * n + 3, 2 * n + 2 * h + 3, 2)))
    )
    near = polynomial(y * s.square(), plan[4]) * polynomial(y, norm_series).rsqrt()
    if power:
        near = near * s.pow(power)
    if h:
        near = near * y.pow(h)
    return torch.where(small, leading * near, regular)


class SphericalBesselBasis(torch.nn.Module):
    """Radial modes normalized in the measure ``r**2 dr`` on a ball.

    Parameters
    ----------
    cutoff : float
        Radius of the ball.
    order : int or sequence of int
        Nonnegative spherical orders, in output order.
    num_basis : int or sequence of int, optional
        Number of modes per order.
    trainable : bool, optional
        Learn wave numbers and normalize each mode at its current frequency.
        Signed frequency parameters represent their magnitude.
    max_eigenvalue : float, optional
        Largest initial squared wave number. Mutually exclusive with ``num_basis``.
        Defaults to the eighth order-zero eigenvalue rounded up to an integer.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.nn import SphericalBesselBasis
    >>> basis = SphericalBesselBasis(6., order=(0, 1), num_basis=(3, 2))
    >>> basis(torch.zeros(4, 1), derivative=1).shape
    torch.Size([4, 5])
    """

    def __init__(
        self,
        cutoff: float = 6.0,
        order: int | list[int] | tuple[int, ...] = 0,
        num_basis: int | list[int] | tuple[int, ...] | None = None,
        trainable: bool = False,
        *,
        max_eigenvalue: float | None = None,
    ) -> None:
        super().__init__()
        self.order = (order,) if isinstance(order, int) else tuple(order)
        roots = initial_roots(cutoff, self.order, num_basis, max_eigenvalue)
        self.widths = tuple(len(z) for z in roots)
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=torch.float64))
        self.fixed_j0 = self.order == (0,) and not trainable
        self.bessel_parameters = tuple(
            tuple(spherical_bessel_parameters(n, d) for d in range(3))
            for n in self.order
        )
        if self.fixed_j0:
            self.register_buffer(
                "bessel_weights",
                torch.arange(1, self.widths[0] + 1, dtype=torch.float64)
                * (math.pi / cutoff),
            )
            self.register_buffer(
                "prefactor", torch.tensor(math.sqrt(2.0 / cutoff), dtype=torch.float64)
            )
        elif trainable:
            self.zeros = torch.nn.Parameter(
                torch.from_numpy(np.concatenate(roots))[None]
            )
            self.register_buffer("normalizer", None)
            self.norm_series = tuple(
                tuple(
                    float(v) / (2 * n + 2 * i + 3)
                    for i, v in enumerate(np.convolve(p[0][4], p[0][4]))
                )
                for n, p in zip(self.order, self.bessel_parameters)
            )
        else:
            from scipy.special import spherical_jn

            self.register_buffer("zeros", torch.from_numpy(np.concatenate(roots))[None])
            norm = [
                math.sqrt(2.0 / cutoff**3) / np.abs(spherical_jn(n + 1, z))
                for n, z in zip(self.order, roots)
            ]
            self.register_buffer(
                "normalizer", torch.from_numpy(np.concatenate(norm))[None]
            )

    def forward(self, r: torch.Tensor, *, derivative: int = 0) -> torch.Tensor:
        """Evaluate modes or radial derivatives.

        Parameters
        ----------
        r : torch.Tensor
            Distances on the ball, of shape ``(..., 1)``.
        derivative : int, optional
            Nonnegative derivative order with respect to ``r``.

        Returns
        -------
        torch.Tensor
            Mode values of shape ``(..., sum(widths))``.
        """
        if type(derivative) is not int or derivative < 0:
            raise ValueError("derivative must be a nonnegative integer.")
        if self.fixed_j0:
            k = self.bessel_weights
            value = SphericalBesselJn.apply(
                0, derivative, k * r, self.bessel_parameters[0]
            )
            if derivative:
                value = value * k.pow(derivative)
            return (self.prefactor * (k * value)).to(r.dtype)

        c = self.cutoff.double()
        z = self.zeros[0].double()
        if self.normalizer is None:
            s = r.double() / c
            scale = c.pow(-1.5 - derivative)
            blocks = [
                normalized_mode(n, s, group, derivative, p, coefficients)
                for n, group, p, coefficients in zip(
                    self.order,
                    z.split(self.widths, -1),
                    self.bessel_parameters,
                    self.norm_series,
                )
            ]
        else:
            k = z / c
            argument = r.double() * k
            scale = self.normalizer[0].double()
            if derivative:
                scale = scale * k.pow(derivative)
            if len(self.order) == 1:
                value = SphericalBesselJn.apply(
                    self.order[0], derivative, argument, self.bessel_parameters[0]
                )
                return (value * scale).to(r.dtype)
            blocks = [
                SphericalBesselJn.apply(n, derivative, x, p)
                for n, x, p in zip(
                    self.order, argument.split(self.widths, -1), self.bessel_parameters
                )
            ]
        values = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=-1)
        return (values * scale).to(r.dtype)

    def extra_repr(self) -> str:
        return f"cutoff={self.cutoff.item():g}, order={self.order}, num_basis={self.widths}"
