"""Channel-only adaptation, derivatives and merging across representations."""

import pytest
import torch

from equivariantx import co2, co3, nn, o2, o3


@pytest.mark.parametrize("space", [o3, co3, o2, co2])
@pytest.mark.parametrize("layout", ["mul_ir", "ir_mul"])
@pytest.mark.parametrize("method", [nn.LoRAFT, nn.DoRAFT])
def test_adapt_linear(space, layout, method, device):
    label = "2e" if space in (o3, co3) else "2m"
    layer = space.Linear(
        f"4x0e+4x{label}",
        f"6x0e+3x{label}",
        layout=layout,
        backend="cuda" if torch.device(device).type == "cuda" else "torch",
        weight_layout="flat" if layout == "mul_ir" else "list",
    ).to(device=device, dtype=torch.float64)
    x = torch.randn(
        3, layer.irreps_in.dim, device=device, dtype=torch.float64, requires_grad=True
    )
    initial = layer(x)
    layer.add_adapter(method, rank=2, alpha=4)
    torch.testing.assert_close(layer(x), initial)
    expected = []
    for w, adapter in zip(layer.base_matrices(), layer.ft_adapters):
        with torch.no_grad():
            adapter.B.normal_()
        value = w + 2 * adapter.A @ adapter.B
        if method is nn.DoRAFT:
            value = value * (adapter.magnitude / value.norm(dim=0))
        expected.append(value)
    actual = layer(x)
    reference = layer(x, expected)
    torch.testing.assert_close(actual, reference)
    params = (x, *layer.ft_adapters.parameters())

    def derivatives(y):
        grad = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
        return torch.autograd.grad(grad.square().mean(), params)

    for a, b in zip(derivatives(actual), derivatives(reference)):
        torch.testing.assert_close(a, b)
    layer.merge_adapter()
    layer.merge_adapter()
    torch.testing.assert_close(layer(x), reference)
    assert not hasattr(layer, "ft_adapters")


def test_dora_zero_column():
    weight = torch.zeros(8, 3)
    adapter = nn.DoRAFT(weight, rank=2)
    result = adapter(weight)
    assert torch.equal(result, weight)
    gradient = torch.autograd.grad(result.sum(), adapter.B, create_graph=True)[0]
    assert gradient.abs().max() > 0
    mixed = torch.autograd.grad(gradient.square().sum(), adapter.magnitude)[0]
    torch.testing.assert_close(mixed, 2 * gradient.square().sum(0) * 1000)


def test_adapt_coupled_paths_only():
    tp = o3.TensorProduct(
        "2x0e+3x1o",
        "4x0e+3x0e",
        "5x0e+3x1o",
        [(0, 0, 0, "uvw", True), (1, 1, 1, "uuu", True)],
        backend="torch",
    )
    saved = tp.weight[1].clone()
    tp.add_adapter(nn.DoRAFT, rank=2)
    assert tp.ft_adapters[0].A.shape == (8, 2)
    assert tp.ft_adapters[1] is None
    with torch.no_grad():
        tp.ft_adapters[0].B.normal_()
    x = torch.randn(5, tp.irreps_in1.dim)
    y = torch.randn(5, tp.irreps_in2.dim)
    expected = tp(x, y, [tp.ft_adapters[0](tp.weight[0]), saved])
    torch.testing.assert_close(tp(x, y), expected)
    tp.merge_adapter()
    torch.testing.assert_close(tp(x, y), expected)
    assert torch.equal(tp.weight[1], saved)
