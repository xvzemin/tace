################################################################################
# Authors: deepmd-kit contributors
# License: LGPL-3.0-or-later
################################################################################

# SPDX-License-Identifier: LGPL-3.0-or-later
# Adapted from deepmd-kit b5bc7fc9eebb90bc1c61a365bdb2b8ace1aae14a.
# Flash-Muon: Tianyang Lin (MIT), https://github.com/lintianyang/flash-muon
# Gram Newton–Schulz: https://github.com/Dao-AILab/gram-newton-schulz

"""Newton–Schulz matrix iterations used by Muon."""

import torch

# DeepSeek-V4 §2.4: a fast polynomial followed by two polishing iterations.
NS_STEPS_FAST: int = 8
NS_STEPS_POLISH: int = 2
NS_COEFF_FAST: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
NS_COEFF_POLISH: tuple[float, float, float] = (2.0, -1.5, 0.5)
NS_EPS: float = 1e-7
# Polar Express coefficients with the safety scaling used in the reference repo
_GRAM_NS_UNMODIFIED_POLAR_EXPRESS_COEFFICIENTS: tuple[
    tuple[float, float, float], ...
] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
GRAM_NS_SAFETY_FACTOR: float = 1.05
POLAR_EXPRESS_COEFFICIENTS: tuple[tuple[float, float, float], ...] = tuple(
    (
        a / GRAM_NS_SAFETY_FACTOR,
        b / GRAM_NS_SAFETY_FACTOR**3,
        c / GRAM_NS_SAFETY_FACTOR**5,
    )
    for a, b, c in _GRAM_NS_UNMODIFIED_POLAR_EXPRESS_COEFFICIENTS
)


def _matmul_transpose_assign(d_in: torch.Tensor, d_out: torch.Tensor) -> None:
    """Compute a Gram matrix into the existing workspace."""
    torch.mm(d_in, d_in.T, out=d_out)


def buffered_newton_schulz(
    G: torch.Tensor,
    buf1: torch.Tensor,
    buf2: torch.Tensor,
) -> torch.Tensor:
    """Two-stage Newton–Schulz iteration with preallocated symmetric buffers."""

    X = G.to(dtype=torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=NS_EPS)

    fast_a, fast_b, fast_c = NS_COEFF_FAST
    for _ in range(NS_STEPS_FAST):
        _matmul_transpose_assign(X, buf1)  # buf1 = X @ X.T = A
        _matmul_transpose_assign(buf1, buf2)  # buf2 = A @ A.T = A² (A symmetric)
        B = fast_b * buf1 + fast_c * buf2
        X = fast_a * X + B @ X

    polish_a, polish_b, polish_c = NS_COEFF_POLISH
    for _ in range(NS_STEPS_POLISH):
        _matmul_transpose_assign(X, buf1)
        _matmul_transpose_assign(buf1, buf2)
        B = polish_b * buf1 + polish_c * buf2
        X = polish_a * X + B @ X

    if transposed:
        X = X.transpose(-2, -1)

    return X


def batched_newton_schulz(
    G: torch.Tensor,
) -> torch.Tensor:
    """Batched DeepSeek-V4 Newton–Schulz iterations inside the optimizer graph."""

    if G.ndim != 3:
        raise ValueError("Batched Newton-Schulz expects a 3D tensor (B, m, n).")

    X = G.to(dtype=torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)

    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=NS_EPS)

    fast_a, fast_b, fast_c = NS_COEFF_FAST
    for _ in range(NS_STEPS_FAST):
        A = torch.bmm(X, X.transpose(-2, -1))
        gram_update = torch.baddbmm(A, A, A, beta=fast_b, alpha=fast_c)
        X = torch.baddbmm(X, gram_update, X, beta=fast_a, alpha=1.0)

    polish_a, polish_b, polish_c = NS_COEFF_POLISH
    for _ in range(NS_STEPS_POLISH):
        A = torch.bmm(X, X.transpose(-2, -1))
        gram_update = torch.baddbmm(A, A, A, beta=polish_b, alpha=polish_c)
        X = torch.baddbmm(X, gram_update, X, beta=polish_a, alpha=1.0)

    if transposed:
        X = X.transpose(-2, -1)

    return X


class GramNewtonSchulz:
    """
    Orthogonalize rectangular matrices with the fixed Gram Newton-Schulz setup
    used by HybridMuon.
    """

    def __init__(self) -> None:
        # Gram path uses NS_EPS (same numerical role as Standard NS norm clamp).
        # It intentionally does NOT share the smaller ADAM_EPS, because the
        # Polar-Express recipe normalizes before its first iteration and a
        # looser floor is safer under fp32→fp16 cast.
        self.ns_epsilon = float(NS_EPS)
        self.ns_coefficients = tuple(
            (float(a), float(b), float(c)) for a, b, c in POLAR_EXPRESS_COEFFICIENTS
        )
        self._restart_iteration_set = frozenset((2,))

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """
        Orthogonalize a tensor of rectangular matrices.

        Runs as plain eager launches: the whole optimizer step is captured
        into one CUDA graph, which absorbs the launch overhead of every
        iteration and forbids nested graph or compiler regions inside.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor with shape ``(m, n)``, ``(batch, m, n)``, or any tensor
            whose last two dimensions are matrix dimensions.

        Returns
        -------
        torch.Tensor
            Orthogonalized tensor with the same shape and dtype as ``X``.
        """
        return self._orthogonalize_impl(X)

    def _orthogonalize_impl(self, X: torch.Tensor) -> torch.Tensor:

        original_shape = X.shape
        if X.ndim == 2:
            X = X.unsqueeze(0)
        elif X.ndim > 3:
            X = X.reshape(-1, *X.shape[-2:])

        original_dtype = X.dtype
        X = X.to(torch.float32)

        should_transpose = X.size(-2) > X.size(-1)
        if should_transpose:
            X = X.mT

        X = X / (X.norm(dim=(-2, -1), keepdim=True) + self.ns_epsilon)
        X = X.to(torch.float16)
        X = self._gram_newton_schulz(X)

        if should_transpose:
            X = X.mT

        return X.to(original_dtype).reshape(original_shape)

    def _gram_newton_schulz(self, X: torch.Tensor) -> torch.Tensor:

        gram_matrix = torch.bmm(X, X.mT)
        batch_size = gram_matrix.size(0)
        identity = (
            torch.eye(
                gram_matrix.size(-1),
                device=X.device,
                dtype=X.dtype,
            )
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
            .contiguous()
        )
        transform = None

        for idx, (coef_a, coef_b, coef_c) in enumerate(self.ns_coefficients):
            if idx in self._restart_iteration_set and idx != 0:
                X = torch.bmm(transform, X)
                gram_matrix = torch.bmm(X, X.mT)
                transform = None

            poly = torch.baddbmm(
                gram_matrix,
                gram_matrix,
                gram_matrix,
                beta=coef_b,
                alpha=coef_c,
            )

            if idx == 0 or idx in self._restart_iteration_set:
                # Q_k = Z_k + a * I
                transform = poly + coef_a * identity
            else:
                # Q_k = Q_{k-1} @ (Z_k + a * I) = a * Q_{k-1} + Q_{k-1} @ Z_k
                transform = torch.baddbmm(
                    transform,
                    transform,
                    poly,
                    beta=coef_a,
                    alpha=1.0,
                )

            if (
                idx < len(self.ns_coefficients) - 1
                and idx + 1 not in self._restart_iteration_set
            ):
                # RZ_k = a * R_k + R_k @ Z_k
                gram_poly = torch.baddbmm(
                    gram_matrix,
                    gram_matrix,
                    poly,
                    beta=coef_a,
                    alpha=1.0,
                )
                # R_{k+1} = a * RZ_k + Z_k @ RZ_k
                gram_matrix = torch.baddbmm(
                    gram_poly,
                    poly,
                    gram_poly,
                    beta=coef_a,
                    alpha=1.0,
                )

        return torch.bmm(transform, X)
