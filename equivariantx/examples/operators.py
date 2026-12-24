"""Tensor products and message-passing blocks shared by the EQX examples."""

import math

import numpy as np
import torch
from e3nn import o3
from torch import nn

from equivariantx import co3, o2
from equivariantx import o3 as spherical

EXACT = ("cgtp", "ictp", "ictd", "o2_cgtp", "w6j_cgtp")
INTERACTIONS = ("cgtp", "ictd", "o2_cgtp", "o2_linear", "gtp", "mtp")
PRODUCTS = ("cgtp", "ictd", "o2", "gtp", "mtp")
LABELS = {
    "cgtp": "CGTP",
    "ictp": "ICTP",
    "ictd": "ICTD",
    "o2": "O(2)",
    "o2_cgtp": "O(2)-CGTP",
    "o2_linear": "O(2)-Linear",
    "w6j_cgtp": "Wigner 6j (unit third input)",
    "gtp": "GTP",
    "mtp": "MTP",
}
FACTORIZED = {"gtp": spherical.GauntTensorProduct, "mtp": spherical.MatrixTensorProduct}


def hidden_irreps(degree, channels):
    return o3.Irreps([(channels, (l, p)) for l in range(degree + 1) for p in (1, -1)])


def planar_irreps(degree, channels):
    return o2.Irreps(
        " + ".join(
            f"{channels}x{ir}"
            for ir in ["0e", "0o", *(f"{m}m" for m in range(1, degree + 1))]
        )
    )


def instructions(left, right, out, mode):
    return [
        (i, j, k, mode, True)
        for i, a in enumerate(left)
        for j, b in enumerate(right)
        for k, c in enumerate(out)
        if c.ir in a.ir * b.ir
    ]


def recoupled(cls, left, right, out, paths, backend):
    # Coupling to a fixed unit scalar is an identity, not a magnetic third input.
    identity = [(i, 0, i, "uvu", False) for i in range(len(out))]
    return cls(
        left,
        right,
        "0e",
        out,
        out,
        paths,
        identity,
        shared_weights=False,
        internal_weights=False,
        recouple=True,
        backend=backend,
    )


def sphere_rule(degree):
    """Directions and probability weights integrating harmonics through degree."""
    z, weights = np.polynomial.legendre.leggauss((degree + 2) // 2)
    z, weights = torch.from_numpy(z), torch.from_numpy(weights)
    nphi = degree + 1
    phi = torch.arange(nphi, dtype=z.dtype) * (2 * math.pi / nphi)
    radius = (1 - z.square()).sqrt()[:, None]
    x, y = radius * phi.cos(), radius * phi.sin()
    return torch.stack([x, y, z[:, None].expand_as(x)], -1).reshape(
        -1, 3
    ), weights.repeat_interleave(nphi) / (2 * nphi)


class AlignedBinary(nn.Module):
    """Expand an arbitrary right tensor in a finite set of zonal harmonics."""

    def __init__(self, left, right, out, paths, backend):
        super().__init__()
        angular = o3.Irreps([(1, ir) for _, ir in right])
        self.tp = o2.O3TensorProduct(
            left,
            angular,
            out,
            [(i, j, k, "uvu", w) for i, j, k, _, w in paths],
            backend=backend,
            internal_weights=False,
            shared_weights=False,
        )
        self.weight_numel = self.tp.weight_numel
        self.blocks = list(zip(right.slices(), angular.slices()))
        self.channels = left[0].mul
        self.rhs_channels = right[0].mul
        self.register_buffer("harmonic_index", torch.tensor([j for _, j, *_ in paths]))
        directions, weights = sphere_rule(2 * right.lmax)
        harmonics = spherical.spherical_harmonics(
            angular, directions, True, "component"
        )
        self.register_buffer("analysis", (weights[:, None] * harmonics).T)
        degree = max(left.lmax, right.lmax, out.lmax)
        rotation = (
            o2.WignerD(degree, degree, backend="torch")
            .double()
            .forward_packed(directions)
        )
        self.register_buffer("frames", rotation)

    def forward(self, x, y, weight):
        n, q = len(x), len(self.frames)
        scales = torch.stack(
            [
                y[:, s].reshape(n, self.rhs_channels, -1) @ self.analysis[t]
                for s, t in self.blocks
            ],
            -1,
        ).permute(0, 2, 3, 1)
        if self.rhs_channels == 1:
            amplitudes = scales[..., 0].flatten(0, 1)
            factors = weight[:, None].expand(-1, q, -1).reshape(n * q, -1)
        else:
            amplitudes = None
            factors = (
                weight.reshape(n, 1, -1, self.channels)
                * scales.index_select(2, self.harmonic_index)
            ).reshape(n * q, -1)
        frames = self.frames.expand(n, -1, -1).reshape(n * q, -1)
        values = self.tp(
            x[:, None].expand(-1, q, -1).reshape(n * q, -1),
            frames,
            frames,
            factors,
            amplitudes,
        )
        return values.reshape(n, q, -1).sum(1)


class RecoupledBinary(nn.Module):
    """Apply the unit-scalar 6j specialization separately to each matching channel."""

    def __init__(self, left, right, out, paths, backend):
        super().__init__()
        self.channels = left[0].mul if right[0].mul > 1 else 1
        self.widths = [[ir.dim for _, ir in rep] for rep in (left, right, out)]
        if self.channels > 1:
            left, right, out = [
                o3.Irreps([(1, ir) for _, ir in rep]) for rep in (left, right, out)
            ]
        self.tp = recoupled(
            spherical.Wigner6jTensorProduct,
            left,
            right,
            out,
            [(i, j, k, "uvu", w) for i, j, k, _, w in paths],
            backend,
        )
        self.weight_numel = self.tp.weight_numel1 * self.channels

    def forward(self, x, y, weight):
        n, c = len(x), self.channels
        if c > 1:

            def unpack(v, dims):
                return torch.cat(
                    [
                        block.reshape(n, c, d)
                        for block, d in zip(v.split([c * d for d in dims], -1), dims)
                    ],
                    -1,
                ).flatten(0, 1)

            x, y = unpack(x, self.widths[0]), unpack(y, self.widths[1])
            weight = weight.reshape(n, -1, c).transpose(1, 2).reshape(n * c, -1)
        result = self.tp(x, y, x.new_ones(n * c, 1), weight, x.new_empty(n * c, 0))
        if c > 1:
            result = torch.cat(
                [b.reshape(n, -1) for b in result.split(self.widths[2], -1)], -1
            )
        return result


class BinaryProduct(nn.Module):
    """Couple two independent tensors using the method's native coordinates."""

    def __init__(self, method, left, right, out, mode, backend, *, external):
        super().__init__()
        self.method = method
        options = dict(
            shared_weights=not external, internal_weights=not external, backend=backend
        )
        self.left = self.right = self.output = nn.Identity()
        if method in ("ictp", "ictd"):
            self.left = co3.ChangeOfBasis(left, backend=backend)
            self.right = co3.ChangeOfBasis(right, backend=backend)
            self.output = co3.ChangeOfBasis(out, inverse=True, backend=backend)
        if method in FACTORIZED:
            self.tp = FACTORIZED[method](left, right, out, **options)
        else:
            paths = instructions(
                left, right, out, "u1u" if method == "o2" and mode == "uvu" else mode
            )
            if method == "o2_cgtp":
                self.left = spherical.TransposeIrrepsLayout(
                    left, source="mul_ir", target="ir_mul", backend=backend
                )
                self.output = spherical.TransposeIrrepsLayout(
                    out, source="ir_mul", target="mul_ir", backend=backend
                )
                self.tp = AlignedBinary(left, right, out, paths, backend)
                self.weight_numel = self.tp.weight_numel
                return
            if method == "w6j_cgtp":
                self.tp = RecoupledBinary(left, right, out, paths, backend)
                self.weight_numel = self.tp.weight_numel
                return
            cls = {
                "cgtp": spherical.TensorProduct,
                "ictp": co3.ictp.TensorProduct,
                "ictd": co3.ictd.TensorProduct,
                "o2": o2.TensorProduct,
            }[method]
            self.tp = cls(left, right, out, paths, **options)
        self.weight_numel = self.tp.weight_numel

    def forward(self, x, y, weight=None):
        return self.tp(x, y, weight)


class Interaction(nn.Module):
    """Linear up, edge convolution and aggregation, followed by linear down.

    With a path specification, each path keeps its channels until linear down.
    ICTP and ICTD then accept and return full Cartesian tensors.
    """

    def __init__(self, method, hidden, backend, *, path_spec=None):
        super().__init__()
        self.method = method
        edge = spherical.harmonic_irreps(hidden.lmax)
        if path_spec is None:
            paths, out = instructions(hidden, edge, hidden, "uvu"), hidden
        else:
            paths, out = path_spec
        options = dict(shared_weights=False, internal_weights=False, backend=backend)
        self.cartesian = method in ("ictp", "ictd") and path_spec is not None
        if self.cartesian:
            self.up = co3.Linear(hidden, hidden, backend=backend)
            self.down = co3.Linear(
                out.simplify(), hidden, project=method == "ictd", backend=backend
            )
        else:
            self.up = spherical.Linear(hidden, hidden, backend=backend)
            self.down = spherical.Linear(out.simplify(), hidden, backend=backend)
        self.encode = self.decode = nn.Identity()
        self.harmonics = spherical.SphericalHarmonics(
            edge, normalize=True, normalization="component"
        )
        if method in ("ictp", "ictd"):
            module = co3.ictp if method == "ictp" else co3.ictd
            if self.cartesian and method == "ictd":
                options["project"] = False
            tp = module.TensorProduct(hidden, edge, out, paths, **options)
            self.conv = co3.CartesianTensorProductConv(
                tp, backend=backend, symmetric_inputs=self.cartesian
            )
            if not self.cartesian:
                self.encode = co3.ChangeOfBasis(hidden, backend=backend)
                self.decode = co3.ChangeOfBasis(hidden, inverse=True, backend=backend)
        elif method in ("cgtp", "o2_cgtp", "o2_linear"):
            self.encode = spherical.TransposeIrrepsLayout(
                hidden, source="mul_ir", target="ir_mul", backend=backend
            )
            self.decode = spherical.TransposeIrrepsLayout(
                out, source="ir_mul", target="mul_ir", backend=backend
            )
            if method == "o2_linear":
                frame = o2.LocalFrame(hidden, backend=backend)
                local = frame.irreps_out
                self.local_linear = o2.Linear(local, local, backend=backend)
                self.conv = o2.UvO2TensorProductConv(
                    frame,
                    [self.local_linear],
                    [],
                    frame,
                    use_target=False,
                    backend=backend,
                )
            elif method == "o2_cgtp":
                tp = o2.O3TensorProduct(hidden, edge, out, paths, **options)
                self.conv = o2.O2O3TensorProductConv(
                    tp, backend=backend, method="wigner"
                )
            else:
                tp = spherical.TensorProduct(hidden, edge, out, paths, **options)
                self.conv = spherical.O3TensorProductConv(tp, backend=backend)
        elif method == "w6j_cgtp":
            self.conv = recoupled(
                spherical.Wigner6jTensorProductConv,
                hidden,
                edge,
                out,
                paths,
                backend,
            )
        else:
            tp = FACTORIZED[method](hidden, edge, hidden, **options)
            cls = {
                "mtp": spherical.MatrixTensorProductConv,
                "gtp": spherical.GauntTensorProductConv,
            }[method]
            self.conv = cls(tp, backend=backend)
        self.weight_numel = (
            self.conv.weight_numel1 if method == "w6j_cgtp" else self.conv.weight_numel
        )
        self.radial = nn.Linear(8, self.weight_numel, bias=False)

    def forward(self, x, vectors, index, radial):
        x = self.encode(self.up(x))
        projection = self.radial.weight.T
        if self.method == "o2_cgtp":
            y = self.conv(
                x, radial, projection, None, None, index, len(x), vectors=vectors
            )
        elif self.method == "o2_linear":
            y = self.conv(
                x,
                None,
                radial,
                index,
                None,
                None,
                radial.new_ones(len(radial), 1),
                (self.local_linear.weight, self.local_linear.bias),
                vectors=vectors,
                radial_network=self.radial,
            )
        elif self.method in FACTORIZED:
            y = self.conv(x, self.harmonics(vectors), index, self.radial(radial))
        elif self.method == "w6j_cgtp":
            y = self.conv(
                x,
                self.harmonics(vectors),
                x.new_ones(len(x), 1),
                index,
                self.radial(radial),
                x.new_empty(len(radial), 0),
                len(x),
            )
        else:
            y = self.conv(x, None, radial, projection, index, vectors=vectors)
        return self.down(self.decode(y))


def radial_basis(vectors, cutoff):
    r = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True) / cutoff
    centers = torch.linspace(0, 1, 8, device=r.device, dtype=r.dtype)
    return (-16 * (r - centers).square()).exp() * (1 - r).clamp_min(0).square()
