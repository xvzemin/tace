"""Shared precision, derivative and equivariance checks for operator tests."""

import ast
import doctest
from pathlib import Path

import pytest
import torch

import equivariantx
from equivariantx import co2

ROOT = Path(equivariantx.__file__).resolve().parent


def check_method_precision(module, cases):
    """Reject unsupported operands before public methods cast or combine them."""
    from torch.utils._pytree import tree_flatten, tree_unflatten

    for name, args, kwargs in cases:
        function = getattr(module, name)
        function(*args, **kwargs)
        values, spec = tree_flatten((args, kwargs))
        floating = [
            i
            for i, value in enumerate(values)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
        ]
        assert floating
        for index in floating:
            for dtype in (torch.float16, torch.bfloat16, torch.complex64):
                changed = list(values)
                changed[index] = values[index].to(dtype)
                inputs, options = tree_unflatten(changed, spec)
                with pytest.raises(TypeError, match="float32 or float64"):
                    function(*inputs, **options)
        device = values[floating[0]].device.type
        with torch.autocast(device, dtype=torch.bfloat16):
            with pytest.raises(TypeError, match="autocast"):
                function(*args, **kwargs)


def has_documentation_examples(path):
    """Collect executable examples, excluding commented usage sketches."""
    parser = doctest.DocTestParser()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if parser.get_examples(ast.get_docstring(node) or ""):
                return True
    return False


def check_cartesian_representation_precision(space, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    d, label = (2, "2m") if space is co2 else (3, "2e")
    representations = (
        space.Irrep("0e"),
        space.Irrep(label),
        space.Irreps("2x" + label),
        space.Irreps(),
    )
    for representation in representations:
        for dtype in (torch.float16, torch.bfloat16, torch.complex64):
            matrix = torch.eye(d, dtype=dtype, device=device)
            with pytest.raises(TypeError, match="float32 or float64"):
                representation.D_from_matrix(matrix)
        for dtype in (torch.float32, torch.float64):
            matrix = torch.eye(d, dtype=dtype, device=device)
            assert representation.D_from_matrix(matrix).dtype == dtype
            with torch.autocast(device, dtype=torch.bfloat16):
                with pytest.raises(TypeError, match="autocast"):
                    representation.D_from_matrix(matrix)
        for shape in ((d,), (d, d + 1), (1, d + 1, d + 1)):
            with pytest.raises(ValueError, match="trailing shape"):
                representation.D_from_matrix(torch.ones(shape, device=device))


def check_cartesian_representation_transforms(space, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    d, label = (2, "2m") if space is co2 else (3, "2e")
    matrix = (torch.randn(3, d, d, device=device) * 0.2).requires_grad_()
    for direct_sum in (False, True):
        representation = (
            space.Irreps("2x" + label) if direct_sum else space.Irrep(label)
        )

        def oracle(matrix):
            blocks = [torch.kron(value, value) for value in matrix]
            if direct_sum:
                blocks = [torch.block_diag(value, value) for value in blocks]
            return torch.stack(blocks)

        actual, expected = representation.D_from_matrix(matrix), oracle(matrix)
        for _ in range(4):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            actual, expected = [
                torch.autograd.grad(value.sin().sum(), matrix, create_graph=True)[0]
                for value in (actual, expected)
            ]
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        direction = torch.randn_like(matrix)
        torch.testing.assert_close(
            torch.func.jvp(representation.D_from_matrix, (matrix,), (direction,)),
            torch.func.jvp(oracle, (matrix,), (direction,)),
        )
        torch.testing.assert_close(
            torch.func.vmap(representation.D_from_matrix)(matrix), oracle(matrix)
        )
        compiled = torch.compile(
            representation.D_from_matrix, backend="aot_eager", fullgraph=True
        )
        torch.testing.assert_close(compiled(matrix), oracle(matrix))


def transverse_reference(tensor, direction, rank):
    """Independent transverse projection using the two helicity projectors."""
    if rank == 0:
        return tensor + 0 * direction[..., :1]
    x, y, z = direction.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(
        -1, (3, 3)
    )
    plane = torch.eye(
        3, device=direction.device, dtype=direction.dtype
    ) - direction.unsqueeze(-1) * direction.unsqueeze(-2)
    matrix = (plane + 1j * cross) * 0.5
    value = tensor.to(matrix.dtype)
    for axis in range(rank):
        value = torch.einsum(
            "...aib,...ji->...ajb",
            value.unflatten(-1, (3**axis, 3, 3 ** (rank - axis - 1))),
            matrix,
        ).flatten(-3)
    return 2 * value.real


def check_forward_ad(operation, reference, inputs):
    """Compare ordinary dual contexts and their reverse derivatives to Torch JVP."""
    from torch.utils._pytree import tree_flatten

    tangents = tuple(torch.randn_like(value) for value in inputs)
    expected = torch.func.jvp(reference, inputs, tangents)
    with torch.autograd.forward_ad.dual_level():
        duals = tuple(
            torch.autograd.forward_ad.make_dual(x, t) for x, t in zip(inputs, tangents)
        )
        values, _ = tree_flatten(operation(*duals))
        actual = [torch.autograd.forward_ad.unpack_dual(value) for value in values]
        primals = [value.primal for value in actual]
        directions = [
            torch.zeros_like(value.primal) if value.tangent is None else value.tangent
            for value in actual
        ]
    expected_primals, _ = tree_flatten(expected[0])
    expected_directions, _ = tree_flatten(expected[1])
    torch.testing.assert_close(
        (primals, directions),
        (expected_primals, expected_directions),
        atol=3e-10,
        rtol=3e-10,
    )
    if all(value.requires_grad for value in inputs):
        losses = [
            sum(v.sin().sum() for v in leaves)
            for leaves in (primals + directions, expected_primals + expected_directions)
        ]
        gradients = [
            torch.autograd.grad(loss, inputs, allow_unused=True) for loss in losses
        ]
        torch.testing.assert_close(gradients[0], gradients[1], atol=3e-9, rtol=3e-9)


def check_linear_forward_ad(space, kind, device):
    """Include feature, shared weight and bias tangents across both backends."""
    vector = "1o" if space.__name__.endswith(".co3") else "1m"
    a, b = f"4x0e+4x{vector}", f"2x0e+4x{vector}"
    modules = {}
    for backend in ("torch", "cuda"):
        layer = (
            space.UuLinear(a, b, 2, backend=backend)
            if kind == "uu"
            else space.Linear(
                a,
                b,
                biases=True,
                shared_weights=True,
                internal_weights=False,
                backend=backend,
            )
        )
        modules[backend] = layer.to(device=device, dtype=torch.float64)
    layer = modules["torch"]
    values = [
        torch.randn(3, layer.irreps_in.dim, device=device, dtype=torch.float64),
        torch.randn(layer.weight_numel, device=device, dtype=torch.float64),
    ]
    if kind == "linear":
        values.append(torch.randn(layer.bias_numel, device=device, dtype=torch.float64))
    check_forward_ad(
        modules["cuda"], modules["torch"], tuple(v.requires_grad_() for v in values)
    )


def package_script(script):
    """Load the checked-out EQX operators before executing an AOTI package."""
    from pathlib import Path

    import equivariantx

    root = str(Path(equivariantx.__file__).resolve().parent.parent)
    return f"import sys\nsys.path.insert(0, {root!r})\nimport equivariantx\n" + script
