"""Restriction of three-dimensional STF tensors to a transverse plane."""

import torch

from equivariantx import co3, o2
from equivariantx.utils.layout import check_layout, feature_layout

from ..ops import resolve_backend
from ..ops.precision import validate_module_precision, validate_precision
from ..ops.torch.co2 import local_frame as torch_kernel
from .basis import path_matrix
from .irreps import Irrep, Irreps
from .restriction import Restriction, restriction_matrix, restriction_scale


def execution(module, features):
    """Resolve the frame backend without importing native kernels on CPU."""
    if module.backend == "cuda" and features.is_cuda:
        from ..ops.cuda.co2 import local_frame as cuda_kernel

        return cuda_kernel
    return torch_kernel


def transform_tensor(tensor, matrix, rank, *, backend=None):
    """Apply a rectangular map to all indices of a Cartesian tensor.

    Parameters
    ----------
    tensor : torch.Tensor
        Flattened tensors of shape (..., input_size**rank).
    matrix : torch.Tensor
        Broadcastable maps of shape (..., output_size, input_size).
    rank : int
        Non-negative Cartesian rank.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use Torch.
    """
    backend = resolve_backend(backend, tensor.device)
    validate_precision((tensor, matrix))
    if backend == "cuda" and tensor.is_cuda:
        from ..ops.cuda.co2 import local_frame as cuda_kernel

        return cuda_kernel.transform_tensor(tensor, matrix, rank)
    return torch_kernel.transform_tensor(tensor, matrix, rank)


class LocalFrame(torch.nn.Module):
    """Restrict Cartesian O(3) features to Cartesian O(2) irreps.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps : co3.Irreps or str
        Input representations.
    mmax : int, optional
        Largest retained planar tensor order. Defaults to the largest rank.
    basis_change : bool, optional
        Unify the reflection action of natural and unnatural parity at
        positive orders. Defaults to True.
    method : {"direct", "rotation", "projection"}, optional
        Direct rectangular contractions, full Cartesian rotation, or
        three-dimensional transverse projection. Defaults to "direct".
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use Torch.

    Notes
    -----
    Rotation matrices map the reference direction onto the positive y axis.
    Their z and x rows define the two planar axes. All tensor contractions
    use Cartesian indices; no Wigner-D matrices are constructed. The output
    uses the selected layout with ``2**m`` entries per channel.
    Keeping every order makes the map invertible on the STF subspace.
    ``projection`` first constructs ``3**m`` transverse tensors. ``rotation``
    first rotates the full ``3**l`` tensor. ``direct`` avoids both intermediates.
    Wide direct maps can share the rotated Cartesian rows across channels.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2, co3
    >>> frame = co2.LocalFrame("2x1o + 2x2e")
    >>> x = co3.Irreps("2x1o + 2x2e").randn(4, -1)
    >>> rotation = torch.eye(3).expand(4, 3, 3)
    >>> torch.testing.assert_close(frame.to_global(frame(x, rotation), rotation), x)
    """

    def __init__(
        self,
        irreps,
        mmax=None,
        basis_change=True,
        *,
        method="direct",
        backend=None,
        layout="mul_ir",
    ):
        backend = resolve_backend(backend)
        super().__init__()
        if method not in ("direct", "rotation", "projection"):
            raise ValueError("method must be 'direct', 'rotation', or 'projection'.")
        self.backend = backend
        self.method = method
        self.irreps_in = co3.Irreps(irreps)
        self.lmax = max((ir.l for _, ir in self.irreps_in), default=0)
        if mmax is not None and (not isinstance(mmax, int) or mmax < 0):
            raise ValueError("mmax must be a non-negative integer.")
        self.mmax = self.lmax if mmax is None else min(mmax, self.lmax)
        self.basis_change = basis_change
        self.irreps_out = Irreps(
            o2.LocalFrame.restrict(self.irreps_in.spherical(), self.mmax)
        )
        self.input_dim, self.output_dim = self.irreps_in.dim, self.irreps_out.dim
        self.restrictions = torch.nn.ModuleDict(
            {
                str(ir.l): Restriction(ir.l)
                for _, ir in self.irreps_in
                if method == "projection"
            }
        )
        entries, offsets = [], [0] * len(self.irreps_out)
        for (mul, ir), section in zip(self.irreps_in, self.irreps_in.slices()):
            paths = []
            for m in range(min(ir.l, self.mmax) + 1):
                local_ir = Irrep(m, ir.p * (-1) ** ir.l if m == 0 else 0, ir.t)
                index = self.irreps_out.index(local_ir)
                paths.append((index, slice(offsets[index], offsets[index] + mul)))
                offsets[index] += mul
                name = f"basis_{ir.l}_{m}"
                if not hasattr(self, name):
                    matrix = self.basis_matrix(ir.l, m)
                    if method != "projection":
                        matrix = matrix * restriction_scale(ir.l, m)
                    self.register_buffer(
                        name,
                        matrix.to(torch.get_default_dtype()),
                        persistent=False,
                    )
                    if method == "rotation":
                        self.register_buffer(
                            f"indices_{ir.l}_{m}",
                            self.planar_indices(ir.l, m),
                            persistent=False,
                        )
            entries.append((section, mul, ir.l, ir.p != (-1) ** ir.l, tuple(paths)))
        self.entries = tuple(entries)
        self.frame_codes = {}
        if method != "projection":
            for l in sorted({ir.l for _, ir in self.irreps_in}):
                matrices, codes = self.frame_matrices(l)
                self.frame_codes.update(codes)
                for name, value in matrices.items():
                    if value.is_floating_point():
                        value = value.to(torch.get_default_dtype())
                    self.register_buffer(name, value, persistent=False)
        self.layout = check_layout(layout)
        self.global_layout = feature_layout(
            self.irreps_in, self.layout, "mul_ir", self.backend
        )
        self.local_layout = feature_layout(
            self.irreps_out, self.layout, "mul_ir", self.backend
        )

    @staticmethod
    def basis_matrix(l, m):
        """Return the fixed planar convention matching spherical O(2) features."""
        rows = [l] if m == 0 else [l + m, l - m]
        change = restriction_matrix(l, m)[:, rows].T
        basis = path_matrix(m)
        return basis @ change @ basis.T

    @staticmethod
    def planar_indices(l, m):
        """Select m planar indices followed by l-m longitudinal indices."""
        indices = torch.arange(2**m, dtype=torch.long, device="cpu")
        planar = torch.zeros_like(indices)
        for k in range(m):
            planar = planar + 2 * (1 - ((indices // 2**k) % 2)) * 3**k
        return planar * 3 ** (l - m) + (3 ** (l - m) - 1) // 2

    @classmethod
    def analysis_matrix(cls, l, mmax):
        """Return the Cartesian restriction rows at the reference axis."""
        rows = []
        for m in range(mmax + 1):
            basis = cls.basis_matrix(l, m) * restriction_scale(l, m)
            block = basis.new_zeros(2**m, 3**l)
            block[:, cls.planar_indices(l, m)] = basis
            rows.append(block)
        return torch.cat(rows)

    @classmethod
    def synthesis_matrix(cls, l, mmax):
        """Return the fixed Cartesian reconstruction matrix at the y axis."""
        basis = co3.path_matrix(l)
        blocks = [
            restriction_scale(l, m)
            * cls.basis_matrix(l, m)
            @ basis.index_select(0, cls.planar_indices(l, m))
            for m in range(mmax + 1)
        ]
        return basis @ torch.cat(blocks, dim=0).T

    def frame_matrices(self, l):
        """Return reference-axis matrices and exact signed Cartesian row repetitions."""
        mmax = min(l, self.mmax)
        synthesis = self.synthesis_matrix(l, mmax)
        matrices, codes = {f"synthesis_{l}": synthesis}, {}
        if self.method != "direct" or not 2 <= l <= 4:
            return matrices, codes
        analysis = self.analysis_matrix(l, mmax)
        matrices[f"analysis_{l}"] = analysis
        if l < 3 or mmax < 2:
            return matrices, codes
        for name, rows in (("analysis", analysis), ("synthesis", synthesis.T)):
            # Equal (possibly opposite) rows stay equal under every rotation.
            pivot = rows.gather(1, rows.abs().argmax(1, keepdim=True)).flatten()
            signs = torch.where(
                pivot < 0, -torch.ones_like(pivot), torch.ones_like(pivot)
            )
            unique, index = torch.unique(
                rows * signs[:, None], dim=0, return_inverse=True
            )
            key = f"{name}_{l}"
            matrices[f"{key}_rows"] = unique
            matrices[f"{key}_index"] = index
            matrices[f"{key}_signs"] = signs
            codes[key] = tuple(((index + 1) * signs.long()).tolist())
        return matrices, codes

    def rotate(self, features, rotation):
        """Rotate every Cartesian index, retaining the full input layout."""
        validate_module_precision(self, (features, rotation))
        if features.shape[-1] != self.input_dim or rotation.shape[-2:] != (3, 3):
            raise ValueError("Incorrect feature or rotation shape.")
        return execution(self, features).rotate(self, features, rotation)

    def to_local(self, features, rotation):
        """Extract each planar STF order in two-dimensional Cartesian storage.

        Parameters
        ----------
        features : torch.Tensor
            STF features of shape ``(..., irreps_in.dim)``.
        rotation : torch.Tensor
            Proper alignment matrices of shape ``(..., 3, 3)``.
        """
        if self.global_layout is not None:
            features = self.global_layout(features)
        validate_module_precision(self, (features, rotation))
        if features.shape[-1] != self.input_dim or rotation.shape[-2:] != (3, 3):
            raise ValueError("Incorrect feature or rotation shape.")
        result = execution(self, features).to_local(self, features, rotation)
        return (
            self.local_layout.inverse(result)
            if self.local_layout is not None
            else result
        )

    def to_global(self, features, rotation):
        """Reconstruct global STF features from the retained planar orders."""
        if self.local_layout is not None:
            features = self.local_layout(features)
        validate_module_precision(self, (features, rotation))
        if features.shape[-1] != self.output_dim or rotation.shape[-2:] != (3, 3):
            raise ValueError("Incorrect feature or rotation shape.")
        result = execution(self, features).to_global(self, features, rotation)
        return (
            self.global_layout.inverse(result)
            if self.global_layout is not None
            else result
        )

    def forward(self, features, rotation):
        return self.to_local(features, rotation)

    def extra_repr(self):
        return f"{self.irreps_in} -> {self.irreps_out}, method={self.method}"

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for _, _, l, _, paths in self.entries:
            for m in range(len(paths)):
                name = f"basis_{l}_{m}"
                matrix = self.basis_matrix(l, m)
                if self.method != "projection":
                    matrix = matrix * restriction_scale(l, m)
                self._buffers[name] = matrix.to(getattr(self, name))
        if self.method != "projection":
            for l in {ir.l for _, ir in self.irreps_in}:
                matrices, _ = self.frame_matrices(l)
                for name, matrix in matrices.items():
                    if matrix.is_floating_point():
                        self._buffers[name] = matrix.to(getattr(self, name))
        return self
