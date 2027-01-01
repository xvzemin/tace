"""Periodic displacements, their adjoints and angular derivatives."""

import torch

from ...utils.autograd import forward_ad_active, gradient_mask
from ...utils.metadata import kernel_plan, parse_metadata
from ...utils.outputs import direction_outputs


def edge_vectors(positions, lattice, edges, shifts, batch, *, backend=None):
    """Compute directed periodic displacements without merging periodic images.

    Parameters
    ----------
    positions : torch.Tensor
        Cartesian node coordinates of shape (N, 3).
    lattice : torch.Tensor
        Row lattice vectors of shape (B, 3, 3), in the same units as positions.
    edges : torch.Tensor
        Source and target node indices of shape (2, E).
    shifts : torch.Tensor
        Integer target image translations of shape (E, 3).
    batch : torch.Tensor
        Graph indices of shape (N,). Both endpoints belong to the same graph.
    backend : {None, "torch", "cuda"}, optional
        Execution provider. By default use the configured provider on CUDA.

    Returns
    -------
    torch.Tensor
        Displacements of shape (E, 3), differentiable in positions and lattice.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.utils import edge_vectors
    >>> x = torch.zeros(1, 3)
    >>> edge_vectors(x, torch.eye(3)[None], torch.tensor([[0], [0]]),
    ...              torch.tensor([[1, 0, 0]]), torch.tensor([0]))
    tensor([[1., 0., 0.]])
    """
    from ..registry import get_kernel, resolve_backend

    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or lattice.ndim != 3
        or lattice.shape[1:] != (3, 3)
        or edges.ndim != 2
        or edges.size(0) != 2
        or shifts.shape != (edges.size(1), 3)
        or batch.shape != (positions.size(0),)
    ):
        raise ValueError("Invalid periodic graph dimensions.")
    if (
        positions.dtype not in (torch.float32, torch.float64)
        or lattice.dtype != positions.dtype
    ):
        raise TypeError(
            "Positions and lattice must share float32 or float64 precision."
        )
    if any(t.dtype not in (torch.int32, torch.int64) for t in (edges, batch, shifts)):
        raise TypeError(
            "Edge indices, shifts and graph indices must be int32 or int64."
        )
    if any(t.device != positions.device for t in (lattice, edges, batch, shifts)):
        raise ValueError("Periodic graph inputs must share a device.")
    provider = resolve_backend(backend, positions.device)
    if forward_ad_active():
        provider = "torch"
    return get_kernel("edge_vectors", provider)(
        positions, lattice, edges, shifts, batch
    )


@torch.library.custom_op("eqx::edge_vectors", mutates_args=(), device_types="cuda")
def edge_vectors_cuda(
    positions: torch.Tensor,
    lattice: torch.Tensor,
    edges: torch.Tensor,
    shifts: torch.Tensor,
    batch: torch.Tensor,
) -> torch.Tensor:
    from .cuda.geometry import apply_edges

    return apply_edges(
        positions, edges, shifts, batch, lattice.size(0), lattice=lattice
    )[0]


@edge_vectors_cuda.register_fake
def edge_vectors_fake(positions, lattice, edges, shifts, batch):
    return positions.new_empty((edges.size(1), 3))


def edge_context(ctx, inputs, output):
    positions, lattice, edges, shifts, batch = inputs
    ctx.save_for_backward(edges, shifts, batch)
    ctx.cells = lattice.size(0)


def edge_backward(ctx, gradient):
    edges, shifts, batch = ctx.saved_tensors
    dx, dh = edge_pullback(
        gradient, edges, shifts, batch, ctx.cells, ctx.needs_input_grad[1]
    )
    return dx, dh if ctx.needs_input_grad[1] else None, None, None, None


edge_vectors_cuda.register_autograd(edge_backward, setup_context=edge_context)


def edge_pullback(
    gradient, edges, weights, batch, cells, cell_grad=True, *, use_cuda=True
):
    """Scatter relative gradients and sum weight ⊗ gradient by graph."""
    if use_cuda and gradient.is_cuda and not forward_ad_active():
        return edge_pullback_cuda(gradient, edges, weights, batch, cells, cell_grad)
    source, target = edges
    dx = gradient.new_zeros((batch.size(0), 3))
    dx = dx.index_add(0, target, gradient).index_add(0, source, gradient, alpha=-1)
    dh = gradient.new_zeros((cells if cell_grad else 0, 3, 3))
    if cell_grad:
        outer = weights.to(gradient.dtype).unsqueeze(-1) * gradient.unsqueeze(1)
        dh = dh.index_add(0, batch[source], outer)
    return dx, dh


@torch.library.custom_op("eqx::edge_pullback", mutates_args=(), device_types="cuda")
def edge_pullback_cuda(
    gradient: torch.Tensor,
    edges: torch.Tensor,
    weights: torch.Tensor,
    batch: torch.Tensor,
    cells: int,
    cell_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .cuda.geometry import apply_edges

    if (
        gradient.shape != (edges.size(1), 3)
        or edges.shape != (2, gradient.size(0))
        or weights.shape != gradient.shape
        or batch.ndim != 1
        or cells < 0
    ):
        raise ValueError("Invalid edge gradient shapes.")
    if gradient.dtype not in (torch.float32, torch.float64) or any(
        v.dtype not in (torch.int32, torch.int64) for v in (edges, batch)
    ):
        raise TypeError("Expected real gradients and integer graph indices.")
    return apply_edges(gradient, edges, weights, batch, cells, cell_grad=cell_grad)


@edge_pullback_cuda.register_fake
def pullback_fake(gradient, edges, weights, batch, cells, cell_grad):
    return gradient.new_empty((batch.size(0), 3)), gradient.new_empty(
        (cells if cell_grad else 0, 3, 3)
    )


def pullback_context(ctx, inputs, output):
    gradient, edges, weights, batch, ctx.cells, ctx.cell_grad = inputs
    ctx.save_for_backward(
        edges, weights, batch, gradient if ctx.needs_input_grad[2] else None
    )


def pullback_backward(ctx, dx, dh):
    edges, weights, batch, gradient = ctx.saved_tensors
    dw = dg = None
    if ctx.needs_input_grad[0]:
        if not ctx.cell_grad:
            dh = dx.new_zeros((ctx.cells, 3, 3))
        if weights.is_floating_point() or forward_ad_active():
            from .torch.geometry import edge_vectors as reference

            dg = reference(dx, dh, edges, weights, batch)
        else:
            dg = edge_vectors_cuda(dx, dh, edges, weights, batch)
    if ctx.cell_grad and gradient is not None:
        dw = (dh[batch[edges[0]]] * gradient.unsqueeze(1)).sum(-1)
    return dg, None, dw, None, None, None


edge_pullback_cuda.register_autograd(pullback_backward, setup_context=pullback_context)


@torch.library.custom_op("eqx::direction_contraction", mutates_args=())
def direction_contraction(
    metadata: str,
    program: str,
    vectors: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
    operands: list[torch.Tensor],
    use_cuda: bool,
) -> list[torch.Tensor]:
    """Evaluate angular contractions without independent matrix adjoints."""
    from .. import get_kernel

    backend = "cuda" if vectors.is_cuda and use_cuda else "torch"
    return get_kernel("direction_contraction", backend)(
        metadata, program, vectors, source, target, operands, use_cuda
    )


@direction_contraction.register_fake
def direction_fake(metadata, program, vectors, source, target, operands, use_cuda):
    return direction_outputs(program, operands)


def setup_context(ctx, inputs, output):
    metadata, program, vectors, source, target, operands, use_cuda = inputs
    ctx.kernel_metadata = metadata
    ctx.use_cuda = use_cuda
    ctx.program = parse_metadata(program)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(vectors, source, target, *operands)


def backward(ctx, grad_outputs):
    vectors, source, target, *operands = ctx.saved_tensors
    required = (ctx.needs_input_grad[2], False, False, *ctx.needs_input_grad[5])
    if ctx.use_cuda:
        required = gradient_mask(
            (vectors, source, target, *operands), required, offset=0
        )
    values = list(operands)
    cotangents = {}
    for slot, gradient in enumerate(grad_outputs):
        if gradient is not None:
            cotangents[slot] = len(values)
            values.append(gradient)
    terms, destinations = {}, {}
    direction_slot = None
    placeholder = len(values)
    if required[0]:
        values.append(vectors.new_empty(1).expand_as(vectors))
    plan = kernel_plan(ctx.kernel_metadata)
    for rank, mapping, weighted_only, pairs in ctx.program:
        for output, slot in pairs:
            if slot not in cotangents or (
                output == 2 and not operands[mapping[2]].numel()
            ):
                continue
            replacement = list(mapping)
            replacement[output] = cotangents[slot]
            weighted = plan.has_unweighted and (weighted_only or output in (1, 2))
            key = rank, tuple(replacement), weighted
            for role, index in enumerate(mapping):
                if role not in (output, 3, 4) and required[3 + index]:
                    destination = destinations.setdefault(index, len(destinations))
                    terms.setdefault(key, []).append((role, destination))
    if required[0]:
        direction_slot = len(destinations)
        for rank, mapping, weighted_only, pairs in ctx.program:
            for output, slot in pairs:
                if slot not in cotangents or (
                    output == 2 and not operands[mapping[2]].numel()
                ):
                    continue
                replacement = list(mapping)
                replacement[output] = cotangents[slot]
                replacement.append(placeholder)
                weighted = plan.has_unweighted and (weighted_only or output in (1, 2))
                key = rank + 1, tuple(replacement), weighted
                terms.setdefault(key, []).append((7 + rank, direction_slot))
    gradients = [None] * len(operands)
    direction_gradient = None
    if terms:
        program = tuple((*key, tuple(pairs)) for key, pairs in terms.items())
        results = direction_contraction(
            ctx.kernel_metadata,
            repr(program),
            vectors,
            source,
            target,
            values,
            ctx.use_cuda,
        )
        for index, slot in destinations.items():
            gradients[index] = results[slot]
        if direction_slot is not None:
            # d n = omega x n. Radial amplitudes remain separate operands.
            if vectors.is_cuda and ctx.use_cuda:
                from .wigner import alignment_cuda

                direction_gradient = alignment_cuda(
                    repr("direction_gradient"), [vectors, results[direction_slot]]
                )[0]
            else:
                direction_gradient = torch.linalg.cross(
                    results[direction_slot], vectors
                ) / vectors.square().sum(-1, keepdim=True)
    return None, None, direction_gradient, None, None, gradients, None


direction_contraction.register_autograd(backward, setup_context=setup_context)
