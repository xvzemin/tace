"""Fourier transforms for real O(2) representations."""

import math
from collections import Counter

import torch

from ..ops import config, resolve_backend
from ..ops.precision import validate_module_precision
from ..ops.torch.o2 import o2grid as torch_kernel
from ..utils.layout import channel_permutation, check_layout, feature_layout
from .irreps import Irrep, Irreps

__all__ = ["O2Grid"]


def execution(module, features):
    if getattr(module, "backend", "torch") == "cuda" and features.is_cuda:
        from ..ops.cuda.o2 import o2grid

        return o2grid
    return torch_kernel


class O2Grid(torch.nn.Module):
    """Transform O(2) features to circular grids per channel.

    Parameters
    ----------
    irreps : Irreps, str, or sequence
        Input and reconstructed representation.
        Requires ``C x 0e + C x 0o`` and ``2C x m`` at every order from one
        to ``mmax``, with ``C > 0``. Multiplicities are summed over repeated
        entries, so ``2C x m`` may also be supplied as ``C x m + C x m``.
        Time-odd inputs require the same multiplicities in both time sectors.
    resolution : int, optional
        Angular samples per grid, at least ``2 * mmax + 1``. Defaults to
        ``4 * mmax + 1``, where ``mmax`` is the largest input order.
    normalization : {"component", "norm", "integral"}, optional
        ``"component"`` gives equal grid variance per order for unit-variance
        coefficients. ``"norm"`` assumes unit expected squared norm per
        order. ``"integral"`` uses harmonics orthonormal under ``d alpha``.
        Two sets are combined by an orthogonal sum-and-difference transform.
        For ``"integral"``, the measure is ``d alpha`` summed over the grids.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use Torch.
    dtype : torch.dtype, optional
        Buffer dtype. Defaults to the default floating-point dtype.
    device : torch.device or str, optional
        Buffer device. Defaults to the default device.

    Attributes
    ----------
    num_sheets : int
        Two reflection sheets, or four sheets when time-odd irreps are present.
    num_channels : int
        Number of grid channels, equal to ``C``.
    irreps_in1, irreps_in2 : Irreps
        Representations for separate inputs. Each has ``C`` copies per order
        in increasing order, starting with ``0e`` and ``0o``, respectively.
        Time-even entries precede time-odd entries when both are present.
    grid_shape : tuple of int
        ``(num_channels, num_sheets, resolution)``.
    grid : torch.Tensor
        Angles of shape ``(resolution,)``, in radians.
    weights : torch.Tensor
        Quadrature weights of shape ``(resolution,)``, summing to one.

    Notes
    -----
    The first and second sets contain ``0e`` and ``0o``, respectively, and
    ``C`` copies of each positive-order irrep. For a combined input, the
    first ``C`` copies at each positive order enter the first set. The second
    set uses the inverse of the fixed O(2) basis change on positive orders.
    Their normalized sum and difference are exchanged by reflection.

    With time-odd inputs, a second sum-and-difference transform makes time
    reversal exchange the two sets of reflection sheets.
    Apply the same pointwise activation to every sheet. Projection of a
    degree-d polynomial is exactly O(2)-equivariant up to roundoff when
    ``resolution > (d + 1) * mmax``. General nonlinearities require a
    resolution-convergence check.

    Examples
    --------
    Apply a cubic activation on both reflection sheets without aliasing.

    >>> from equivariantx import o2
    >>> grid = o2.O2Grid("2x0e + 2x0o + 4x1m", resolution=5)
    >>> x = grid.irreps.randn(5, -1)
    >>> values = grid.to_grid(x)
    >>> values.shape
    torch.Size([5, 2, 2, 5])
    >>> grid.from_grid(values.pow(3)).shape
    torch.Size([5, 12])
    """

    def __init__(
        self,
        irreps,
        resolution=None,
        *,
        normalization="component",
        layout="ir_mul",
        backend=None,
        dtype=None,
        device=None,
    ):
        backend = resolve_backend(backend, device)
        super().__init__()
        self.backend = backend
        self.layout = check_layout(layout)
        self.irreps = Irreps(irreps)
        self.time_parities = (
            (1, -1) if any(ir.t == -1 for _, ir in self.irreps) else (1,)
        )
        self.dim = self.irreps.dim
        self.mmax = max(0, self.irreps.mmax)
        self.num_channels = self.irreps.count("0e")
        if self.num_channels == 0:
            raise ValueError("O2Grid requires C copies of 0e, with C > 0.")
        self.irreps_in1, self.irreps_in2 = (
            Irreps(
                [
                    (self.num_channels, Irrep(m, parity if m == 0 else 0, t))
                    for t in self.time_parities
                    for m in range(self.mmax + 1)
                ]
            )
            for parity in (1, -1)
        )
        if self.irreps.regroup() != (self.irreps_in1 + self.irreps_in2).regroup():
            raise ValueError(
                "O2Grid requires C copies of 0e and 0o and 2C copies of each "
                "order from 1 to mmax, with C > 0, in each time-parity sector."
            )
        resolution = 4 * self.mmax + 1 if resolution is None else resolution
        if not isinstance(resolution, int) or resolution < 2 * self.mmax + 1:
            raise ValueError("resolution must be an integer at least 2 * mmax + 1.")
        if normalization not in ("component", "norm", "integral"):
            raise ValueError("normalization must be component, norm, or integral.")
        self.resolution = resolution
        self.normalization = normalization
        self.num_sheets = 2 * len(self.time_parities)
        self.grid_shape = (self.num_channels, self.num_sheets, self.resolution)
        dim = 2 * self.mmax + 1
        self._coefficient_shape = (self.num_channels, self.num_sheets, dim)

        alpha = torch.arange(resolution, dtype=torch.float64, device="cpu")
        alpha = alpha * (2 * math.pi / resolution)
        orders = torch.arange(1, self.mmax + 1, dtype=torch.float64, device="cpu")
        angles = alpha[:, None] * orders
        basis = torch.cat(
            (
                torch.ones_like(alpha[:, None]),
                math.sqrt(2)
                * torch.stack((angles.cos(), angles.sin()), dim=-1).flatten(1),
            ),
            dim=-1,
        )
        scale = torch.ones(dim, dtype=torch.float64, device="cpu")
        if normalization == "component":
            scale[1:] /= math.sqrt(2)
            scale /= math.sqrt(self.mmax + 1)
        elif normalization == "norm":
            scale /= math.sqrt(self.mmax + 1)
        else:
            scale /= math.sqrt(2 * math.pi)
        weights = torch.full_like(alpha, 1 / resolution)
        self._constants = dict(
            grid=alpha,
            weights=weights,
            synthesis=basis * scale,
            analysis=(basis * (weights[:, None] / scale)).T,
        )
        dtype = torch.get_default_dtype() if dtype is None else dtype
        device = torch.get_default_device() if device is None else device
        for name, value in self._constants.items():
            self.register_buffer(
                name, value.to(dtype=dtype, device=device, copy=True), persistent=False
            )

        locations, split_locations, signs = [], [], []
        offsets = Counter()
        for mul, ir in self.irreps:
            for component in range(ir.dim):
                for channel in range(offsets[ir], offsets[ir] + mul):
                    if ir.m == 0:
                        sheet, order, sign = int(ir.p == -1), 0, 1
                    else:
                        sheet = channel // self.num_channels
                        order = 2 * ir.m - 1 + component
                        sign = 1
                        if sheet:
                            # J^{-1}(h_+, h_-) = (h_-, -h_+).
                            order = 2 * ir.m - component
                            sign = -1 if component == 0 else 1
                    split_order = 2 * ir.m - 1 + component if ir.m else 0
                    split_sheet = sheet * len(self.time_parities) + int(ir.t == -1)
                    split_locations.append(
                        (split_sheet * dim + split_order) * self.num_channels
                        + channel % self.num_channels
                    )
                    sheet += 2 * int(ir.t == -1)
                    position = (
                        (channel % self.num_channels) * self.num_sheets + sheet
                    ) * dim + order
                    locations.append(position)
                    signs.append(sign)
            offsets[ir] += mul

        output_index = torch.tensor(locations, dtype=torch.long, device="cpu")
        output_sign = torch.tensor(signs, dtype=torch.int8, device="cpu")
        split_order = torch.tensor(split_locations, dtype=torch.long, device="cpu")
        self.split_layout = feature_layout(
            self.irreps_in1, self.layout, "ir_mul", backend
        )
        if self.split_layout is not None:
            self.split_layout.to(self.grid.device)
        if self.layout == "mul_ir":
            order = channel_permutation(self.irreps).argsort()
            output_index, output_sign, split_order = (
                value.index_select(0, order)
                for value in (output_index, output_sign, split_order)
            )
        input_index = output_index.argsort()
        input_sign = output_sign[input_index]
        split_input_index = split_order[input_index]
        split_output_index = split_input_index.argsort()
        second_index = torch.arange(dim, device="cpu")
        second_index[1:] = (
            second_index[1:].unflatten(0, (self.mmax, 2)).flip(-1).flatten()
        )
        second_sign = torch.ones(dim, dtype=torch.int8, device="cpu")
        second_sign[2::2] = -1
        for name, value in (
            ("input_index", input_index),
            ("input_sign", input_sign),
            ("output_index", output_index),
            ("output_sign", output_sign),
            ("split_input_index", split_input_index),
            ("split_output_index", split_output_index),
            ("split_output_sign", input_sign[split_output_index]),
            ("second_index", second_index),
            ("second_sign", second_sign),
        ):
            self.register_buffer(
                name, value.to(device=self.grid.device), persistent=False
            )

        # Use one summation order for combined, repeated and split irrep blocks.
        bands = self.num_sheets * dim
        self.dense_grid = (
            bands * self.num_sheets * resolution <= config.O2_GRID_MATRIX_ELEMENTS
        )
        self.band_layout = self.layout == "ir_mul" and all(
            mul % self.num_channels == 0 for mul, _ in self.irreps
        )
        if self.dense_grid:
            order = []
            for t in range(len(self.time_parities)):
                for m in range(self.mmax + 1):
                    for k in range(2 if m else 1):
                        for s in range(2):
                            j = 0 if not m else 2 * m - 1 + (k ^ s)
                            order.append((2 * t + s) * dim + j)
            order = torch.tensor(order, dtype=torch.long, device="cpu")
            sheet = torch.tensor(
                [[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64, device="cpu"
            )
            if self.num_sheets == 4:
                sheet = torch.kron(sheet, sheet)
            sheet = sheet / math.sqrt(self.num_sheets)
            for key, basis in (
                ("synthesis", self._constants["synthesis"]),
                ("analysis", self._constants["analysis"].T),
            ):
                matrix = torch.kron(sheet, basis.contiguous()) * input_sign[:bands]
                value = matrix.index_select(1, order).contiguous()
                self._constants[key + "_bands"] = value
                self.register_buffer(
                    key + "_bands",
                    value.to(dtype=dtype, device=device, copy=True),
                    persistent=False,
                )
            for prefix, index in (("", input_index), ("split_", split_input_index)):
                index = index.view(self.num_channels, bands).T.index_select(0, order)
                index = (
                    index[:, 0] // self.num_channels
                    if prefix or self.band_layout
                    else index.flatten()
                )
                identity = torch.equal(index, torch.arange(index.numel(), device="cpu"))
                for key, idx in (("in_bands", index), ("out_bands", index.argsort())):
                    self.register_buffer(
                        prefix + key,
                        None if identity else idx.to(device),
                        persistent=False,
                    )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for name, value in self._constants.items():
            self._buffers[name] = value.to(self._buffers[name], copy=True)
        return self

    def forward(self, features, features2=None):
        """Evaluate O(2) features on the grid.

        Parameters
        ----------
        features : torch.Tensor
            Combined features of shape ``(..., irreps.dim)``, or the first
            coefficient set of shape ``(..., irreps_in1.dim)`` when
            ``features2`` is given. Both use the selected layout.
        features2 : torch.Tensor, optional
            Second coefficient set of shape ``(..., irreps_in2.dim)``, with
            the same leading dimensions as ``features``.

        Returns
        -------
        torch.Tensor
            Values of shape ``(..., num_channels, num_sheets, resolution)``.
        """
        return self.to_grid(features, features2)

    def to_grid(self, features, features2=None):
        """Evaluate circular coefficient sets and combine reflection sheets.

        Parameters
        ----------
        features : torch.Tensor
            Combined features of shape ``(..., irreps.dim)``, or the first
            coefficient set of shape ``(..., irreps_in1.dim)`` when
            ``features2`` is given. Both use the selected layout.
        features2 : torch.Tensor, optional
            Second coefficient set of shape ``(..., irreps_in2.dim)``, with
            the same leading dimensions as ``features``.

        Returns
        -------
        torch.Tensor
            Values of shape ``(..., num_channels, num_sheets, resolution)``.
        """
        validate_module_precision(self, (features, features2))
        if features2 is None:
            if features.ndim < 1 or features.shape[-1] != self.dim:
                raise ValueError(f"Expected {self.dim} features on the last axis.")
        else:
            if features.ndim < 1 or features.shape[-1] != self.irreps_in1.dim:
                raise ValueError(
                    f"Expected {self.irreps_in1.dim} features in each coefficient set."
                )
            if features2.shape != features.shape:
                raise ValueError("Both coefficient sets must have the same shape.")
        if features2 is not None and self.split_layout is not None:
            features, features2 = (
                self.split_layout(features),
                self.split_layout(features2),
            )
        return execution(self, features).to_grid(self, features, features2)

    def from_grid(self, features, *, split=False):
        """Project grid values onto the original O(2) irreps.

        Parameters
        ----------
        features : torch.Tensor
            Values of shape ``(..., num_channels, num_sheets, resolution)``.
        split : bool, optional
            Return the two coefficient sets separately. Defaults to ``False``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Combined features of shape ``(..., irreps.dim)``, or two tensors
            with trailing dimensions ``irreps_in1.dim`` and ``irreps_in2.dim``
            when ``split=True``. All use the selected layout.
        """
        validate_module_precision(self, (features,))
        if features.ndim < 3 or features.shape[-3:] != self.grid_shape:
            raise ValueError(f"Expected trailing grid dimensions {self.grid_shape}.")
        result = execution(self, features).from_grid(self, features, split)
        if split and self.split_layout is not None:
            return tuple(self.split_layout.inverse(value) for value in result)
        return result

    def activate(self, features, act):
        """Apply a pointwise activation on the grid and project to the input irreps.

        Parameters
        ----------
        features : torch.Tensor
            Combined coefficients of shape ``(..., irreps.dim)``.
        act : callable
            Shape-preserving scalar activation, shared by all grid sheets. For
            a polynomial of degree ``d``, use ``resolution > (d + 1) * mmax``
            for an alias-free projection.

        Returns
        -------
        torch.Tensor
            Coefficients of shape ``(..., irreps.dim)``.

        Examples
        --------
        >>> grid = O2Grid("0e + 0o + 2x1m")
        >>> x = grid.irreps.randn(4, -1)
        >>> grid.activate(x, torch.tanh).shape
        torch.Size([4, 6])
        """
        validate_module_precision(self, (features,))
        if features.ndim < 1 or features.shape[-1] != self.dim:
            raise ValueError(f"Expected {self.dim} features on the last axis.")
        return execution(self, features).activate(self, features, act)

    def product(self, features1, features2):
        """Multiply two signals pointwise on the grid and project to the input irreps.

        Parameters
        ----------
        features1, features2 : torch.Tensor
            Combined coefficients with broadcastable leading dimensions and
            trailing dimension ``irreps.dim``. The product projected back to
            ``mmax`` is alias-free when ``resolution > 3 * mmax``.

        Returns
        -------
        torch.Tensor
            Projected coefficients, with the broadcast leading dimensions.

        Examples
        --------
        >>> grid = O2Grid("0e + 0o + 2x1m")
        >>> x = grid.irreps.randn(4, -1)
        >>> grid.product(x, x).shape
        torch.Size([4, 6])
        """
        validate_module_precision(self, (features1, features2))
        if any(x.ndim < 1 or x.shape[-1] != self.dim for x in (features1, features2)):
            raise ValueError(f"Expected {self.dim} features on the last axis.")
        return execution(self, features1).product(self, features1, features2)

    def extra_repr(self):
        return (
            f"irreps={self.irreps}, num_channels={self.num_channels}, "
            f"num_sheets={self.num_sheets}, resolution={self.resolution}, "
            f"normalization={self.normalization}"
        )
