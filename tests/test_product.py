################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import itertools
from copy import deepcopy
from functools import partial

import pytest
import torch
from e3nn import o3

from tace.models.linear import e3nnElementLinear, e3nnMoEElementLinear
from tace.models.mlp import ScaledSiLU
from tace.models.spherical.fused import UuuTensorProduct, UvuTensorProduct
from tace.models.spherical.paths import (
    SymmetricProductPaths,
    asymmetric_contraction_paths,
    generate_paths,
    satisfy,
    symmetric_contraction_paths,
    to_possible_tp_irreps,
)
from tace.models.spherical.prod import (
    PRODUCT,
    AsymmetricContraction,
    FullyConnectedAsymmetricContraction,
    FullyConnectedSymmetricContraction,
    SymmetricContraction,
)
from tace.models.spherical.tece_oam_rra import BilinearACE, BilinearMoEACE
from tace.models.spherical.wigner6j import (
    O3Wigner6jTensorProductConv,
    wigner_6j,
)
from tace.models.time_reversal import spherical_harmonics_irreps, supports_time_reversal
from tace.utils.env import EQX_KERNELS, acceleration_enabled

pytestmark = pytest.mark.usefixtures("double_precision")


def test_cartesian_stage_requires_stf_projection():
    from equivariantx import co3
    from equivariantx_foundation.models.tace.nonlinear_ace import build_product

    product = co3.TensorProduct(
        "1o", "1o", "2e", [(0, 0, 0, "uuu", False)], backend="torch"
    )
    x = torch.tensor([[1.0, 0.0, 0.0]])
    torch.testing.assert_close(
        product(x, x).reshape(3, 3), torch.diag(x.new_tensor([2, -1, -1])) / 3
    )
    with pytest.raises(ValueError, match="STF projection"):
        build_product(product)


def test_cartesian_high_rank_keeps_factored_projector(monkeypatch):
    from equivariantx_foundation.models.tace.nonlinear_ace import projector_matrix
    from tace.models.cartesian.prod import NonlinearIctdACE

    monkeypatch.setenv("TACE_USE_EQX", "1")
    module = NonlinearIctdACE(
        layer=0,
        num_layers=2,
        num_elements=1,
        Lmax=3,
        lmax=3,
        num_channel=1,
        target_irreps=o3.Irreps("0e+1o+2e+3o"),
        irreps_in=o3.Irreps("0e+1o+2e+3o"),
        correlation=[2, 2],
        l1l2=None,
        bias=False,
        nonlinear=None,
        parity=True,
    )
    assert any(
        stage.tp.irreps_out[i].ir.l == 3
        for stage in module.aces
        for i in stage.tp.projection_indices
    )
    assert not hasattr(module, "eqx_metadata") and not hasattr(module, "eqx_products")
    with pytest.raises(ValueError, match="factored ICTD projector"):
        projector_matrix(3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native CUDA ICTD stages")
@pytest.mark.parametrize("correlation", [2, 3])
def test_cartesian_compiled_training_product_stages(monkeypatch, correlation):
    from contextlib import ExitStack

    from equivariantx import co3
    from tace.models.cartesian.prod import NonlinearIctdACE

    torch.manual_seed(5)
    monkeypatch.setenv("TACE_USE_COMPILE", "1")
    cfg = dict(
        layer=0,
        num_layers=2,
        num_elements=2,
        Lmax=2,
        lmax=2,
        num_channel=2,
        target_irreps=o3.Irreps("0e+1o+2e"),
        irreps_in=o3.Irreps("2x0e+2x1o+2x2e"),
        correlation=[correlation] * 2,
        l1l2=None,
        bias=False,
        nonlinear=None,
        parity=True,
    )
    monkeypatch.setenv("TACE_USE_EQX", "0")
    reference = NonlinearIctdACE(**cfg).cuda().train()
    # A signal from the first-order coefficient must not mask a broken
    # recurrence. Only the final order contributes in either model.
    with torch.no_grad():
        for coefficient in reference.coefs[:-1]:
            for p in coefficient.parameters():
                p.zero_()
    monkeypatch.setenv("TACE_USE_EQX", "1")
    module = NonlinearIctdACE(**cfg).cuda().train()
    assert hasattr(module, "eqx_metadata") and not hasattr(module, "eqx_products")
    assert all(
        stage.tp.backend == "cuda" and stage.tp.kernel_metadata is not None
        for stage in module.aces
    )
    module.load_state_dict(reference.state_dict(), strict=True)
    x = (
        co3.Projector(module.irreps_in, backend="torch")
        .cuda()(torch.randn(3, module.irreps_in.dim, device="cuda"))
        .detach()
        .requires_grad_()
    )
    types = torch.tensor([1, 0, 1], device="cuda")
    batch = torch.zeros_like(types)

    def evaluate(m):
        stages = []
        with ExitStack() as hooks:
            for stage in m.aces:
                hooks.enter_context(
                    stage.tp.register_forward_hook(
                        lambda _m, _a, out: stages.append(out)
                    )
                )
            y = m(x, types, None, batch)
        assert len(stages) == correlation - 1
        params = (x, *m.parameters())
        loss = y.square().sum()
        upstream = torch.autograd.grad(loss, stages, retain_graph=True)
        for stage, grad in zip(m.aces, upstream):
            slices = stage.tp.irreps_out.slices()
            assert any(
                grad[:, slices[i]].abs().max() > 0 for i in stage.tp.projection_indices
            )
        first = torch.autograd.grad(loss, params, create_graph=True)
        mixed = torch.autograd.grad(first[0].square().sum(), params, allow_unused=True)
        return (y, *stages, *first, *mixed)

    expected, actual = evaluate(reference), evaluate(module)
    for a, b in zip(actual, expected, strict=True):
        if b is None:
            assert a is None
        else:
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-8)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA joint ICTD training graph"
)
def test_joint_cartesian_nonlinear_training_efs(monkeypatch):
    from tace.lightning.torch_model import create_model
    from tace.models.adapter import TensorModel
    from tace.models.compile.aot import synthetic_graph_sample
    from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
    from tace.utils.loss.normal import NormalLoss

    torch.manual_seed(17)
    monkeypatch.setenv("TACE_USE_EQX", "0")
    monkeypatch.setenv("TACE_USE_COMPILE", "0")
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        _target_="tace.models.CartesianTACE",
        num_layers=2,
        num_channel=2,
        Lmax=2,
        lmax=2,
        mmax=2,
        cutoff=4.0,
    )
    config["product_basis"].update(type="nonlinear_ictd", correlation=3)
    config["radial_basis"].update(hidden=[4], apply_cutoff=False)
    config["readout_emlp"]["hidden"] = [4]
    config["scale_shift"]["enable"] = False
    keys = ["energy", "forces", "stress"]
    config["target_property"] = keys
    stats = [dict(atomic_numbers=[1], atomic_energy={1: 0.0}, avg_num_neighbors=2.0)]
    ref = create_model(deepcopy(config), stats, keys, []).cuda().train()
    monkeypatch.setenv("TACE_USE_EQX", "1")
    monkeypatch.setenv("TACE_USE_COMPILE", "1")
    model = create_model(deepcopy(config), stats, keys, []).cuda().train()
    model.load_state_dict(ref.state_dict(), strict=True)
    model.readout_fn.compile_backend = "inductor"
    loss_fn = NormalLoss(
        keys,
        ["mae_energy_per_atom", "l2mae_forces", "mae_voigt_stress"],
        [1.0, 2.0, 3.0],
    ).cuda()
    data = synthetic_graph_sample(model)
    data["entropy"] = data["positions"].new_ones(2)
    for key, shape in (("energy", (2,)), ("forces", (4, 3)), ("stress", (2, 3, 3))):
        data[key] = data["positions"].new_full(shape, 0.1)
        data[key + "_weight"] = data["positions"].new_ones(2)
    monkeypatch.setenv("TACE_USE_EQX", "0")
    expected = TensorModel.forward(ref, dict(data))
    target = loss_fn(expected, data)
    gradients = torch.autograd.grad(target, tuple(ref.parameters()), allow_unused=True)
    monkeypatch.setenv("TACE_USE_EQX", "1")
    actual, loss = model.forward_loss(dict(data), loss_fn)
    assert len(model._compiled_cache) == 1
    loss.backward()
    for k in keys:
        torch.testing.assert_close(actual[k], expected[k], atol=2e-9, rtol=5e-8)
    torch.testing.assert_close(loss, target, atol=2e-9, rtol=5e-8)
    active_high_order = False
    for (name, p), other, g in zip(
        model.named_parameters(), ref.parameters(), gradients, strict=True
    ):
        assert p.shape == other.shape and (g is None) == (p.grad is None)
        if g is not None:
            torch.testing.assert_close(p.grad, g, atol=2e-9, rtol=5e-8)
            if ".coefs.2." in name and g.abs().max() > 0:
                active_high_order = True
    assert active_high_order


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["cgtp", "nl_cgtp"])
@pytest.mark.parametrize("correlation", [2, 3, 4])
def test_generalized_product(monkeypatch, device, kind, correlation):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    monkeypatch.setenv("TACE_USE_EQX", str(int(device == "cuda")))
    cls = PRODUCT[kind]
    kwargs = dict(
        layer=0,
        num_layers=1,
        num_elements=2,
        Lmax=1,
        lmax=1,
        num_channel=2,
        target_irreps=o3.Irreps("0e+1e+1o"),
        irreps_in=o3.Irreps("2x0e+2x1o"),
        correlation=[correlation],
        l1l2=None,
        parity=True,
    )
    if correlation == 3:
        kwargs["num_hidden_channel"] = 3
    elif correlation == 2 and kind == "cgtp":
        kwargs["num_hidden_channel"] = kwargs["num_channel"]
    models = []
    for enabled in (False, True):
        with monkeypatch.context() as patch:
            patch.setattr(cls, "use_generalized_cg", enabled)
            model = cls(**kwargs).to(device=device, dtype=torch.float64)
        models.append(model)
    if kind == "cgtp":
        assert isinstance(model.linear_up, torch.nn.Identity) == (
            "num_hidden_channel" not in kwargs
        )
    params = dict(models[0].named_parameters())
    assert params.keys() == dict(models[1].named_parameters()).keys()
    with torch.no_grad():
        for name, param in params.items():
            if name.endswith("bias"):
                param.normal_()
    models[1].load_state_dict(models[0].state_dict(), strict=True)
    x = torch.randn(4, 8, device=device, dtype=torch.float64, requires_grad=True)
    types = torch.tensor([0, 1, 1, 0], device=device)
    delta = torch.randn_like(x)
    residual = x.new_ones((4, models[0].irreps_out.dim))

    def derivatives(model):
        y = model(x, types, residual, None)
        g = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
        h = torch.autograd.grad(
            (g * delta).sum(), (x, *model.parameters()), allow_unused=True
        )
        return y, g, *h

    for a, b in zip(derivatives(models[0]), derivatives(models[1])):
        torch.testing.assert_close(a, b, rtol=2e-9, atol=2e-9)


def test_product_instruction_selection(monkeypatch):
    inp = o3.Irreps("2x0e+2x1o")
    targets = [o3.Irreps("1e")]
    assert symmetric_contraction_paths(inp, targets) == ((),)
    paths = asymmetric_contraction_paths(inp, targets)
    assert paths == (((1, 1, o3.Irrep("1e")),),)
    kwargs = dict(
        layer=0,
        num_layers=1,
        num_elements=1,
        Lmax=1,
        lmax=1,
        num_channel=2,
        target_irreps=targets[0],
        irreps_in=inp,
        correlation=[2],
        l1l2=None,
    )
    monkeypatch.setenv("TACE_USE_EQX", "0")
    model = PRODUCT["nl_cgtp"](**kwargs)
    x = torch.randn(3, 8)
    types = torch.zeros(3, dtype=torch.long)
    torch.testing.assert_close(model(x, types, None, None), torch.zeros(3, 6))
    model = PRODUCT["nl_cgtp"](**kwargs, instructions=paths)
    assert model(x, types, None, None).abs().max() > 0


@pytest.mark.parametrize("kind", ["nl_cgtp", "tace"])
def test_nonlinear_product_alias_and_equivariance(monkeypatch, kind):
    monkeypatch.setenv("TACE_USE_EQX", "0")
    source = o3.Irreps("2x1o+2x0e+2x1o")
    assert PRODUCT["tace"] is PRODUCT["asymmetric_contraction"]
    assert set(PRODUCT.values()) == {
        FullyConnectedSymmetricContraction,
        FullyConnectedAsymmetricContraction,
        SymmetricContraction,
        AsymmetricContraction,
    }
    assert PRODUCT["nl_cgtp"] is FullyConnectedAsymmetricContraction
    model = PRODUCT[kind](
        layer=0,
        num_layers=1,
        num_elements=2,
        Lmax=1,
        lmax=1,
        num_channel=2,
        target_irreps=o3.Irreps("0e+1o"),
        irreps_in=source,
        correlation=[3],
        l1l2=None,
    )
    assert (
        model.linear_up.irreps_out
        == model.linear_up.irreps_out.sort().irreps.simplify()
    )
    x = torch.randn(3, source.dim)
    z = torch.tensor([0, 1, 0])
    rot = -o3.rand_matrix()
    expected = model(x, z, None, None) @ model.irreps_out.D_from_matrix(rot).T
    actual = model(x @ source.D_from_matrix(rot).T, z, None, None)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "parity,expected",
    [
        (False, "0e + 1o + 2e + 3o"),
        (True, "0e + 1o + 1e + 2o + 2e + 3o"),
        (None, "0e + 1o + 1e + 2e + 3o"),
    ],
)
def test_possible_tp_irreps(parity, expected):
    irreps_in1 = o3.Irreps("2x2e + 3x1o + 0e + 1o")
    irreps_in2 = o3.Irreps("1o + 2x0e")
    target = o3.Irreps("4x1e + 0o + 3e + 4e")
    actual = to_possible_tp_irreps(
        irreps_in1, irreps_in2, parity, lmax=3, target_irreps=target
    )
    assert actual == o3.Irreps(expected)
    assert all(mul == 1 for mul, _ in actual)
    assert all(
        any(ir in ir1 * ir2 for _, ir1 in irreps_in1 for _, ir2 in irreps_in2)
        for _, ir in actual
    )
    truncated = to_possible_tp_irreps(
        irreps_in1, irreps_in2, parity, lmax=0, target_irreps=target
    )
    assert truncated == o3.Irreps("0e")
    default_degree = to_possible_tp_irreps(
        irreps_in1, irreps_in2, parity, target_irreps=target
    )
    assert default_degree == o3.Irreps([(mul, ir) for mul, ir in actual if ir.l <= 1])
    assert to_possible_tp_irreps(irreps_in1, irreps_in2) == o3.Irreps("0e + 1o")
    assert to_possible_tp_irreps(
        o3.Irreps("0e"), o3.Irreps("0e"), parity, target_irreps=target
    ) == o3.Irreps("0e")


@pytest.mark.skipif(
    not supports_time_reversal(),
    reason="the installed e3nn does not represent time-reversal parity",
)
def test_possible_tp_irreps_time_reversal():
    actual = to_possible_tp_irreps(
        o3.Irreps("1oo + 1oe"),
        o3.Irreps("1oe"),
        lmax=2,
        target_irreps=o3.Irreps("1ee"),
    )
    assert {(ir.l, ir.p, ir.t) for _, ir in actual} == {
        (ell, 1, time_reversal) for ell in range(3) for time_reversal in (-1, 1)
    }


@pytest.mark.parametrize("mode", ["uuu", "uvu"])
@pytest.mark.parametrize("identical_inputs", [False, True])
@pytest.mark.parametrize("trainable", [False, True])
def test_generate_paths_order(mode, identical_inputs, trainable):
    irreps_in1 = o3.Irreps("2x0e + 3x1o + 1o + 2x2e")
    irreps_in2 = irreps_in1 if identical_inputs else o3.Irreps("1o + 0e + 2e + 1o")
    irreps_out = o3.Irreps("2e + 0e + 1e + 1o + 0e + 3o")
    for restriction in (None, "<", "<=", ">", ">=", "==", "!="):
        paths, outputs = [], []
        for _, ir_out in irreps_out:
            for i, (mul, ir1) in enumerate(irreps_in1):
                for j, (_, ir2) in enumerate(irreps_in2):
                    if (
                        ir_out not in ir1 * ir2
                        or not satisfy(ir1.l, ir2.l, restriction)
                        or not satisfy(ir2.l, ir_out.l, "<=")
                        or not satisfy(ir_out.l, ir1.l, ">=")
                        or (
                            identical_inputs
                            and i == j
                            and (ir1.l + ir2.l - ir_out.l) % 2 == 1
                        )
                    ):
                        continue
                    paths.append((i, j, len(outputs), mode, mode == "uvu" or trainable))
                    outputs.append((mul, ir_out))
        actual = generate_paths(
            irreps_out,
            irreps_in1,
            irreps_in2,
            l1l2=restriction,
            l2l3="<=",
            l3l1=">=",
            e3nn_mode=mode,
            trainable=trainable,
            identical_inputs=identical_inputs,
        )
        assert actual == (paths, o3.Irreps(outputs))


@pytest.mark.parametrize(
    "master,conv,product,expected",
    [
        (None, True, True, (True, True)),
        (None, True, False, (True, False)),
        ("1", True, True, (True, True)),
        ("1", False, True, (False, True)),
        ("1", True, False, (True, False)),
        ("0", True, True, (False, False)),
    ],
)
def test_internal_eqx_selection(monkeypatch, master, conv, product, expected):
    if master is None:
        monkeypatch.delenv("TACE_USE_EQX", raising=False)
    else:
        monkeypatch.setenv("TACE_USE_EQX", master)
    monkeypatch.setitem(EQX_KERNELS, "conv", conv)
    monkeypatch.setitem(EQX_KERNELS, "product", product)
    assert (
        acceleration_enabled("eqx", kernel="conv"),
        acceleration_enabled("eqx", kernel="product"),
    ) == expected


@pytest.mark.parametrize("correlation", [2, 3, 4])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("matrix_weight", ["0", "1"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fused_ace(monkeypatch, correlation, agnostic, matrix_weight, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    import tace.models.spherical.prod as prod

    for name in ("e3nnLinear", "e3nnElementLinear"):
        monkeypatch.setattr(
            prod, name, partial(getattr(prod, name), use_matrix_weight=matrix_weight)
        )
    kwargs = dict(
        layer=0,
        num_layers=1,
        num_elements=2,
        Lmax=1,
        lmax=1,
        num_channel=2,
        target_irreps=o3.Irreps("0e+1o"),
        irreps_in=o3.Irreps("2x0e+2x1o"),
        correlation=[correlation],
        l1l2=None,
        bias=True,
        nonlinear=None,
        agnostic=agnostic,
        parity=True,
    )
    monkeypatch.setenv("TACE_USE_EQX", "0")
    reference = FullyConnectedSymmetricContraction(**kwargs).to(
        device=device, dtype=torch.float64
    )
    monkeypatch.delenv("TACE_USE_EQX", raising=False)
    actual = FullyConnectedSymmetricContraction(**kwargs).to(
        device=device, dtype=torch.float64
    )
    from equivariantx.o3.cgtp import TensorProduct
    from equivariantx.ops.config import DEFAULT_BACKEND

    assert actual.eqx_ace.backend == DEFAULT_BACKEND
    assert all(type(ace.tp) is TensorProduct for ace in actual.aces)
    assert all(type(ace.tp) is o3.TensorProduct for ace in reference.aces)
    actual.load_state_dict(reference.state_dict(), strict=True)
    assert actual.state_dict().keys() == reference.state_dict().keys()
    x = torch.randn(3, 8, device=device, dtype=torch.float64, requires_grad=True)
    types = torch.tensor([0, 1, 0], device=x.device)
    with torch.no_grad():
        for a, b in zip(actual.coefs, reference.coefs):
            if a.bias is not None:
                a.bias.normal_()
                b.bias.copy_(a.bias)
    predictions, derivatives = [], []
    for model in (actual, reference):
        output = model(x, types, None, torch.zeros(3, device=device, dtype=torch.long))
        first = torch.autograd.grad(output.square().sum(), x, create_graph=True)[0]
        second = torch.autograd.grad(
            first.square().sum(),
            (x, *model.parameters()),
            create_graph=True,
            allow_unused=True,
        )
        third = torch.autograd.grad(second[0].square().sum(), x)[0]
        predictions.append(output)
        derivatives.append((first, *second, third))
    torch.testing.assert_close(*predictions, atol=1e-10, rtol=1e-10)
    for a, b in zip(*derivatives):
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-9)


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("matrix_weight", ["0", "1"])
@pytest.mark.parametrize("num_nodes", [0, 5])
def test_element_linear_indexed(moe, matrix_weight, num_nodes):
    """Indexed and expanded element weights preserve derivatives."""
    cls = e3nnMoEElementLinear if moe else e3nnElementLinear
    module = cls(
        "4x0e+4x1o",
        "6x0e+2x1o",
        num_elements=3,
        bias=True,
        use_matrix_weight=matrix_weight,
        **({"num_experts": 2} if moe else {}),
    )
    assert module.torch_linear.backend == "torch"
    from equivariantx.ops.config import DEFAULT_BACKEND

    assert module.eqx_linear.backend == DEFAULT_BACKEND
    with torch.no_grad():
        module.bias.normal_()
    x = torch.randn(num_nodes, 16, requires_grad=True)
    node_type = torch.randint(3, (num_nodes,))
    module.torch_linear.expand_weights = True
    expected = module(x, node_type)
    module.torch_linear.expand_weights = False
    actual = module(x, node_type)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (x, *module.parameters())
    derivatives = [
        torch.autograd.grad(
            y.square().sum(), inputs, retain_graph=True, allow_unused=True
        )
        for y in (actual, expected)
    ]
    for actual_grad, expected_grad in zip(*derivatives):
        if expected_grad is None:
            assert actual_grad is None
        else:
            torch.testing.assert_close(
                actual_grad, expected_grad, rtol=1e-12, atol=1e-12
            )


def product_irreps(irreps_in1, irreps_in2, lmax):
    return o3.Irreps(
        [
            (1, ir)
            for ir in sorted(
                {
                    ir
                    for _, ir1 in irreps_in1
                    for _, ir2 in irreps_in2
                    for ir in ir1 * ir2
                    if ir.l <= lmax
                }
            )
        ]
    )


@pytest.mark.parametrize(
    "irreps,correlation,lmax",
    [
        ("1o", 5, 5),
        ("2e", 3, 6),
        ("1o+1o", 3, 3),
        ("0e+1o+1e", 3, 3),
    ],
)
@pytest.mark.parametrize("use_reduced_path", [False, True])
def test_zero_paths_match_symmetrized_cg(irreps, correlation, lmax, use_reduced_path):
    """Compare against dense CG maps symmetrized over every original input."""
    base = o3.Irreps(irreps)
    symmetric_paths = SymmetricProductPaths(base, use_reduced_path=use_reduced_path)
    irreps_in = base
    selectors = [
        torch.eye(base.dim, dtype=torch.float64)[:, sl] for sl in base.slices()
    ]
    coefficients = selectors
    for nu in range(2, correlation + 1):
        instructions, irreps_out = generate_paths(
            product_irreps(irreps_in, base, lmax),
            irreps_in,
            base,
            e3nn_mode="uuu",
        )
        permutations = list(itertools.permutations(range(nu)))
        expected, nonzero = [], []
        bases = {}
        for i, j, k, mode, trainable in instructions:
            cg = o3.wigner_3j(
                irreps_in[i].ir.l,
                base[j].ir.l,
                irreps_out[k].ir.l,
                dtype=torch.float64,
            )
            value = torch.einsum(
                "...a,xb,abm->...xm", coefficients[i], selectors[j], cg
            )
            value = sum(value.permute(*perm, nu) for perm in permutations) / len(
                permutations
            )
            if value.abs().max() > 1e-12:
                if use_reduced_path:
                    rows = bases.setdefault(irreps_out[k].ir, [])
                    matrix = torch.stack([*rows, value.flatten()])
                    rank = torch.linalg.matrix_rank(matrix, atol=1e-12, rtol=1e-10)
                    if rank == len(rows):
                        continue
                    rows.append(value.flatten())
                expected.append((i, j, len(nonzero), mode, trainable))
                nonzero.append(value)
        actual, irreps_in = symmetric_paths.filter(instructions, irreps_out, base)
        assert actual == expected
        coefficients = nonzero

        if irreps == "1o" and nu == 3:
            # The two vector paths are proportional but not zero.
            assert sum(ir.l == 1 for _, ir in irreps_in) == (
                1 if use_reduced_path else 2
            )
            assert {ir.l for _, ir in irreps_in} == {1, 3}
        if irreps == "2e" and nu == 3:
            # Odd angular degree is not in general forbidden at odd correlation.
            assert {ir.l for _, ir in irreps_in} == {0, 2, 3, 4, 6}


@pytest.mark.parametrize("use_eqx", [False, True])
@pytest.mark.parametrize("use_reduced_path", [False, True])
def test_filtered_products_preserve_values_and_derivatives(
    monkeypatch, use_eqx, use_reduced_path
):
    monkeypatch.setenv("TACE_USE_EQX", str(int(use_eqx)))
    torch.manual_seed(0)
    base = o3.Irreps("2x0e+2x1o+2x1o")
    symmetric_paths = SymmetricProductPaths(base, use_reduced_path=use_reduced_path)
    irreps_in = base
    features = torch.randn(4, base.dim, dtype=torch.float64, requires_grad=True)
    reference = features.detach().clone().requires_grad_()
    actual, expected = features, reference
    for nu in range(2, 5):
        requested = product_irreps(irreps_in, base, 2)
        instructions, irreps_out = generate_paths(
            requested,
            irreps_in,
            base,
            e3nn_mode="uuu",
        )
        unfiltered = o3.TensorProduct(
            irreps_in,
            base,
            irreps_out,
            instructions,
            internal_weights=False,
            shared_weights=False,
        )
        filtered = UuuTensorProduct(
            irreps_in,
            base,
            requested,
            symmetric_paths=symmetric_paths,
        ).double()
        kept = {
            (i, j, filtered.irreps_out[k].ir) for i, j, k, _, _ in filtered.instructions
        }
        slices = [
            sl
            for (i, j, k, _, _), sl in zip(instructions, irreps_out.slices())
            if (i, j, irreps_out[k].ir) in kept
        ]
        assert len(slices) == len(filtered.instructions)
        expected = unfiltered(expected, reference)
        expected = torch.cat([expected[:, sl] for sl in slices], dim=-1)
        actual = filtered(actual, features)
        tolerance = 1e-12
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        irreps_in = filtered.irreps_out

    for _ in range(2):
        actual = torch.autograd.grad(
            actual.square().sum(), features, create_graph=True
        )[0]
        expected = torch.autograd.grad(
            expected.square().sum(), reference, create_graph=True
        )[0]
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


def make_product(irreps, correlation, **kwargs):
    return FullyConnectedSymmetricContraction(
        layer=0,
        num_layers=1,
        num_elements=1,
        Lmax=0,
        lmax=2,
        num_channel=2,
        target_irreps=o3.Irreps("0e"),
        irreps_in=o3.Irreps(irreps),
        correlation=[correlation],
        l1l2=None,
        bias=False,
        parity=True,
        **kwargs,
    ).double()


def fused_nonlinear_product(module, features, types, batch, *, programs=1):
    from torch.utils._python_dispatch import TorchDispatchMode

    class EdgeCalls(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if str(func) in (
                "eqx.edge_program.default",
                "eqx.local_channel_product.default",
            ):
                self.calls += 1
            return func(*args, **(kwargs or {}))

    with EdgeCalls() as dispatch:
        output = module(features, types, None, batch)
    assert dispatch.calls == (programs if features.is_cuda else 0)
    return output


def test_nonlinear_projection_supplies_all_gates(monkeypatch, double_precision):
    monkeypatch.setenv("TACE_USE_EQX", "0")
    product = PRODUCT["nl_cgtp"](
        layer=0,
        num_layers=1,
        num_elements=1,
        Lmax=1,
        lmax=1,
        num_channel=1,
        target_irreps=o3.Irreps("0e"),
        irreps_in=o3.Irreps("0e+1o"),
        correlation=[3],
        l1l2=None,
        bias=False,
    )
    x = torch.randn(3, 4)
    packed = torch.randn(3, product.weight_numel + 3 * product.factor_dim)
    projected = packed.index_select(-1, product.factor_index.argsort())
    monkeypatch.setattr(product.linear_up, "forward", lambda _: projected)
    captured = []
    with product.gate.register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    ):
        product(x, torch.zeros(3, dtype=torch.long), None, None)
    torch.testing.assert_close(captured[0], packed[:, : product.weight_numel])
    assert product.weight_numel == sum(
        order.num_irreps
        for order in (product.irreps_hidden, *(tp.irreps_out for tp in product.aces))
    )


def test_nonlinear_product_without_eqx(monkeypatch):
    """Native product setup does not prepare fusion metadata."""
    import tace.models.spherical.prod as prod
    from tace.models.cartesian.layers import cartesian_modules

    def unexpected(*args):
        pytest.fail("native product setup attempted to prepare a Foundation program")

    monkeypatch.setenv("TACE_USE_EQX", "0")
    monkeypatch.setattr(
        prod.FullyConnectedAsymmetricContraction, "build_eqx", unexpected
    )
    module = prod.FullyConnectedAsymmetricContraction(
        layer=0,
        num_layers=1,
        num_elements=1,
        Lmax=1,
        lmax=1,
        num_channel=2,
        target_irreps=o3.Irreps("0e+1o"),
        irreps_in=o3.Irreps("2x0e+2x1o"),
        correlation=[2],
        l1l2=None,
        parity=True,
    )
    names = ("eqx_metadata", "eqx_products", "eqx_bindings")
    assert not any(hasattr(module, name) for name in names)
    # A previously prepared or deserialized spherical program is not valid
    # in Cartesian storage. It must not survive conversion when fusion is off.
    for name in names:
        setattr(module, name, ("old spherical program",))
    cartesian_modules(module)
    assert not any(hasattr(module, name) for name in names)


@pytest.mark.parametrize("product", ["cgtp", "nl_cgtp"])
@pytest.mark.parametrize("use_reduced_path", [False, True])
def test_native_full_model_trains_on_cpu(
    tmp_path, monkeypatch, product, use_reduced_path
):
    """A native model prepared for CUDA retains its CPU training path."""
    from ase import Atoms
    from torch_geometric.data import Batch

    from tace.dataset.graph import from_atoms
    from tace.dataset.quantity import KeySpecification
    from tace.lightning import create_model, load_tace
    from tace.models.spherical.default import DEFAULT_MODEL_CONFIG

    monkeypatch.setenv("TACE_USE_EQX", "1")
    cfg = deepcopy(DEFAULT_MODEL_CONFIG)
    cfg.update(
        num_layers=2, num_channel=2, Lmax=1, lmax=1, mmax=1, cutoff=3.0, parity=False
    )
    cfg["atomic_basis"].update(type=["cgtp", "so2"], num_head=1)
    cfg["product_basis"].update(
        type=product,
        correlation=3 if use_reduced_path else 2,
        use_reduced_path=use_reduced_path,
    )
    cfg["scale_shift"]["enable"] = False
    stats = [dict(atomic_numbers=[1], atomic_energy={1: 0.0}, avg_num_neighbors=2.0)]
    host = create_model(cfg, stats, ["energy", "forces"], [])
    assert any(
        hasattr(p, "eqx_metadata") or hasattr(p, "eqx_ace") for p in host.modules()
    )
    assert all(
        p.use_reduced_path == use_reduced_path
        for p in host.readout_fn.representation.products
    )
    assert host.readout_fn.representation.interactions[-1].use_eqx
    assert not any(
        type(p).__module__.startswith("equivariantx_foundation") for p in host.modules()
    )
    path = tmp_path / "standard.pt"
    torch.save(host, path)

    device = "cpu"
    graph = from_atoms(
        host.get_torch_element(),
        Atoms("H3", positions=[[0, 0, 0], [0.9, 0, 0], [0.3, 0.7, 0]]),
        host.get_cutoff(),
        max_neighbors=None,
        keyspec=KeySpecification(),
        target_property=["energy", "forces"],
        embedding_property=[],
        training=False,
        neighborlist_backend="ase",
    )
    data = Batch.from_data_list([graph]).to(device).to_dict()

    def step(eqx):
        monkeypatch.setenv("TACE_USE_EQX", str(int(eqx)))
        model = load_tace(path, device=device).train()
        pred = model(dict(data))
        loss = pred["energy"].square().mean() + pred["forces"].square().mean()
        loss.backward()
        params = tuple(model.parameters())
        torch.optim.Adam(params, lr=1e-3).step()
        return pred["energy"], pred["forces"], tuple(p.grad for p in params), params

    expected = step(False)
    torch.testing.assert_close(step(True), expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("matrix_weight", [False, True])
@pytest.mark.parametrize("correlation", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("compiled_training", [False, True])
def test_nonlinear_product(
    monkeypatch, matrix_weight, correlation, dtype, compiled_training
):
    from equivariantx.ops.common.cuda import graph
    from tace.models.linear import e3nnLinear

    device = "cuda" if torch.cuda.is_available() else "cpu"
    monkeypatch.delenv("EQX_USE_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(graph, "MIN_ROWS", 1)
    monkeypatch.setattr(graph, "ROW_BUCKET", 4)
    torch.set_default_dtype(dtype)
    cls = PRODUCT["nl_cgtp"]
    monkeypatch.setenv("TACE_USE_COMPILE", "1" if compiled_training else "0")
    monkeypatch.setenv("TACE_USE_MATRIX_WEIGHT", "1" if matrix_weight else "0")
    kwargs = dict(
        layer=0,
        num_layers=2,
        num_elements=2,
        Lmax=1,
        lmax=1,
        num_channel=2,
        num_hidden_channel=3 if correlation == 3 else None,
        agnostic=correlation != 3,
        target_irreps=o3.Irreps("0e+1o"),
        irreps_in=o3.Irreps("2x0e+2x1o"),
        correlation=[correlation, correlation],
        l1l2=None,
        bias=correlation != 1,
        nonlinear=None,
        parity=True,
    )
    monkeypatch.setenv("TACE_USE_EQX", "0")
    reference = cls(**kwargs).to(device=device, dtype=dtype)
    assert not hasattr(reference, "eqx_metadata")
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if name.endswith("bias"):
                parameter.normal_(std=0.2)
    monkeypatch.setenv("TACE_USE_EQX", "1")
    module = cls(**kwargs).to(device=device, dtype=dtype)
    assert hasattr(module, "eqx_metadata")
    module.load_state_dict(reference.state_dict(), strict=True)
    assert module.state_dict().keys() == reference.state_dict().keys()
    assert (
        dict(module.named_parameters()).keys()
        == dict(reference.named_parameters()).keys()
    )
    assert isinstance(module.linear_up, e3nnLinear)
    assert module.linear_up.irreps_out == module.linear_up.irreps_out.regroup()
    irreps_up = (
        o3.Irreps([(module.weight_numel, "0e")])
        + module.irreps_hidden * module.num_inputs
    )
    assert module.linear_up.irreps_out == irreps_up.regroup()
    for linear, irreps in zip(
        module.coefs, [module.irreps_hidden, *(tp.irreps_out for tp in module.aces)]
    ):
        assert linear.irreps_in == irreps.simplify()
        assert linear.irreps_in.num_irreps == irreps.num_irreps
    assert all(
        isinstance(layer, e3nnLinear if module.agnostic else e3nnElementLinear)
        for layer in module.coefs
    )
    assert isinstance(module.linear, e3nnLinear)
    assert module.num_inputs == correlation
    assert isinstance(module.gate, ScaledSiLU)

    x = (0.2 * torch.randn(3, module.irreps_in.dim, device=device)).requires_grad_()
    types = torch.tensor([0, 1, 0], device=device)
    batch = torch.zeros(3, device=device, dtype=torch.long)
    values, gradients = [], []
    for product in (reference, module):
        monkeypatch.setenv("TACE_USE_EQX", "1" if product is module else "0")
        value = (
            fused_nonlinear_product(
                product,
                x,
                types,
                batch,
                programs=correlation - 1 if compiled_training else 1,
            )
            if product is module
            else product(x, types, None, batch)
        )
        inputs = (x, *product.parameters())
        first = torch.autograd.grad(
            value.square().sum(), inputs, create_graph=True, allow_unused=True
        )
        second = torch.autograd.grad(first[0].square().sum(), inputs, allow_unused=True)
        values.append(value)
        gradients.append((*first, *second))
    tolerance = 5e-5 if dtype == torch.float32 else 1e-8
    forward_tolerance = 5e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(*values, atol=forward_tolerance, rtol=forward_tolerance)
    for expected, actual in zip(*gradients):
        if expected is None:
            assert actual is None
        else:
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)

    alternative = module(x, 1 - types, None, batch)
    if module.agnostic:
        torch.testing.assert_close(
            alternative, values[1], atol=tolerance, rtol=tolerance
        )
    else:
        assert not torch.allclose(alternative, values[1])
    rotation = -o3.rand_matrix()
    transformed = module(
        x @ module.irreps_in.D_from_matrix(rotation).to(x).T, types, None, batch
    )
    torch.testing.assert_close(
        transformed,
        values[1] @ module.irreps_out.D_from_matrix(rotation).to(x).T,
        atol=tolerance,
        rtol=tolerance,
    )
    residual = torch.randn_like(values[1])
    torch.testing.assert_close(module(x, types, residual, batch), values[1] + residual)

    empty_x = x.detach()[:0].requires_grad_()
    empty = module(empty_x, types[:0], None, batch[:0])
    assert empty.shape == (0, module.irreps_out.dim)
    empty_gradients = torch.autograd.grad(
        empty.sum(), (empty_x, *module.parameters()), allow_unused=True
    )
    assert empty_gradients[0].shape == empty_x.shape
    assert all(
        gradient is None or not gradient.count_nonzero() for gradient in empty_gradients
    )
    if correlation == 2 and matrix_weight:
        compiled = torch.compile(module, backend="aot_eager", fullgraph=True)
        actual = compiled(x, types, None, batch)
        torch.testing.assert_close(actual, values[0], atol=tolerance, rtol=tolerance)
        actual.square().sum().backward()
        assert all(p.grad.abs().sum() > 0 for p in module.linear_up.parameters())
        for parameter, expected in zip(module.parameters(), gradients[0][1:]):
            if expected is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(
                    parameter.grad, expected, atol=tolerance, rtol=tolerance
                )
        exported = torch.export.export(module, (x, types, None, batch), strict=True)
        torch.testing.assert_close(
            exported.module()(x, types, None, batch),
            values[0],
            atol=tolerance,
            rtol=tolerance,
        )
    if correlation == 3 and matrix_weight and dtype == torch.float64 and x.is_cuda:
        import equivariantx.ops.common.cuda.execution as execution

        with monkeypatch.context() as patch:
            patch.setattr(execution, "launch", partial(execution.launch, tile_size=2))
            output = module(x, types, None, batch)
            inputs = (x, *module.parameters())
            first = torch.autograd.grad(
                output.square().sum(), inputs, create_graph=True, allow_unused=True
            )
            second = torch.autograd.grad(
                first[0].square().sum(), inputs, allow_unused=True
            )
        torch.testing.assert_close(
            output, values[0], atol=forward_tolerance, rtol=forward_tolerance
        )
        for actual, expected in zip((*first, *second), gradients[0]):
            if expected is None:
                assert actual is None
            else:
                torch.testing.assert_close(
                    actual, expected, atol=tolerance, rtol=tolerance
                )


@pytest.mark.parametrize("correlation", [1, 2, 3])
@pytest.mark.parametrize("matrix_weight", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nonlinear_ictd_product(monkeypatch, correlation, matrix_weight, dtype):
    from equivariantx import co3
    from tace.models.cartesian.layers import cartesian_modules
    from tace.models.cartesian.prod import NonlinearIctdACE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_default_dtype(dtype)
    monkeypatch.setenv("TACE_USE_MATRIX_WEIGHT", "1" if matrix_weight else "0")
    kwargs = dict(
        layer=0,
        num_layers=2,
        num_elements=2,
        Lmax=2,
        lmax=2,
        num_channel=2,
        target_irreps=o3.Irreps("0e+1o+2e"),
        irreps_in=o3.Irreps("2x0e+2x1e+2x1o+2x2e"),
        correlation=[correlation, correlation],
        l1l2=None,
        bias=correlation != 1,
        nonlinear=None,
        parity=True,
    )
    monkeypatch.setenv("TACE_USE_EQX", "0")
    reference = FullyConnectedAsymmetricContraction(**kwargs).to(
        device=device, dtype=dtype
    )
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if name.endswith("bias"):
                parameter.normal_(std=0.2)
    monkeypatch.setenv("TACE_USE_EQX", "1")
    module = NonlinearIctdACE(**kwargs).to(device=device, dtype=dtype)
    parameters = dict(reference.named_parameters())
    assert parameters.keys() == dict(module.named_parameters()).keys()
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            parameter.copy_(parameters[name])
    if correlation == 2 and matrix_weight and dtype == torch.float64:
        converted = deepcopy(reference).cpu()
        original = dict(converted.named_parameters(remove_duplicate=False))
        converted.eqx_products = ("stale spherical channel rows",)
        rng = torch.random.get_rng_state()
        cartesian_modules(converted)
        assert not hasattr(converted, "eqx_products")
        metadata = converted.eqx_metadata
        indices = converted.factor_index.clone()
        converted.build_eqx()
        assert converted.eqx_metadata == metadata
        torch.testing.assert_close(converted.factor_index, indices)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        current = dict(converted.named_parameters(remove_duplicate=False))
        assert current.keys() == original.keys()
        assert all(current[name] is value for name, value in original.items())
        converted.load_state_dict(module.state_dict(), strict=True)
    assert isinstance(module.irreps_in, co3.Irreps)
    assert module.linear_up.irreps_out == module.linear_up.irreps_out.regroup()
    for cartesian, spherical in zip(module.aces, reference.aces):
        assert isinstance(cartesian.tp, co3.TensorProduct)
        assert cartesian.instructions == spherical.instructions
    assert module.weight_numel == reference.weight_numel
    to_cartesian = co3.ChangeOfBasis(reference.irreps_in).to(device=device, dtype=dtype)
    to_spherical = co3.ChangeOfBasis(reference.irreps_out, inverse=True).to(
        device=device, dtype=dtype
    )
    x = (
        0.2 * torch.randn(3, reference.irreps_in.dim, device=device, dtype=dtype)
    ).requires_grad_()
    types = torch.tensor([0, 1, 0], device=device)
    batch = torch.zeros(3, dtype=torch.long, device=device)
    monkeypatch.setenv("TACE_USE_EQX", "0")
    expected_output = reference(x, types, None, batch)
    monkeypatch.setenv("TACE_USE_EQX", "1")
    actual_output = to_spherical(
        fused_nonlinear_product(module, to_cartesian(x), types, batch)
    )
    tolerance = 5e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(
        actual_output, expected_output, atol=tolerance, rtol=tolerance
    )
    gradients = []
    for product, output in ((reference, expected_output), (module, actual_output)):
        inputs = (x, *product.parameters())
        first = torch.autograd.grad(
            output.square().sum(), inputs, create_graph=True, allow_unused=True
        )
        second = torch.autograd.grad(first[0].square().sum(), inputs, allow_unused=True)
        gradients.append((*first, *second))
    for expected, actual in zip(*gradients):
        if expected is None:
            assert actual is None
        else:
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    empty_x = x.detach()[:0].requires_grad_()
    empty = module(to_cartesian(empty_x), types[:0], None, batch[:0])
    assert empty.shape == (0, module.irreps_out.dim)
    empty_gradients = torch.autograd.grad(
        empty.sum(), (empty_x, *module.parameters()), allow_unused=True
    )
    assert empty_gradients[0].shape == empty_x.shape
    assert all(
        gradient is None or not gradient.count_nonzero() for gradient in empty_gradients
    )
    if correlation == 2 and matrix_weight:
        compiled = torch.compile(module, backend="aot_eager", fullgraph=True)
        output = to_spherical(compiled(to_cartesian(x), types, None, batch))
        torch.testing.assert_close(
            output,
            expected_output,
            atol=tolerance,
            rtol=tolerance,
        )
        output.square().sum().backward()
        assert all(p.grad.abs().sum() > 0 for p in module.linear_up.parameters())
        for parameter, expected in zip(module.parameters(), gradients[0][1:]):
            if expected is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(
                    parameter.grad, expected, atol=tolerance, rtol=tolerance
                )
        args = (to_cartesian(x), types, None, batch)
        exported = torch.export.export(module, args, strict=True)
        torch.testing.assert_close(
            to_spherical(exported.module()(*args)),
            expected_output,
            atol=tolerance,
            rtol=tolerance,
        )


def test_asymmetric_horner_matches_dense_and_repeated_mace():
    from tace.models.spherical.symmetric_contraction import U_matrix_real

    device = "cuda" if torch.cuda.is_available() else "cpu"
    angular = o3.Irreps("0e+1o")
    kwargs = dict(
        layer=0,
        num_layers=1,
        num_elements=3,
        Lmax=1,
        lmax=1,
        num_channel=3,
        num_hidden_channel=2,
        target_irreps=o3.Irreps("0e+1o+1e"),
        irreps_in=o3.Irreps("3x0e+3x1o"),
        correlation=[4],
        l1l2=None,
        bias=False,
    )
    module = PRODUCT["tace"](**kwargs).to(device)
    channels = module.num_hidden_channel
    assert (
        module.gate_slice.stop - module.gate_slice.start == module.num_paths * channels
    )
    assert (
        module.linear_up.irreps_out.dim
        == 4 * 2 * angular.dim + module.num_paths * channels
    )
    factors = torch.randn(4, 5, angular.dim, 2, device=device, requires_grad=True)
    weights = torch.randn(
        5, module.num_paths, channels, device=device, requires_grad=True
    )
    direct = module.product(factors.unbind(), weights)
    offset = 0
    blocks = []
    for _, ir in module.irreps_coefs_out:
        terms = []
        for degree in range(4, 0, -1):
            u = U_matrix_real(angular, o3.Irreps([(1, ir)]), degree, use_cueq_cg=False)[
                -1
            ]
            if not u.any():
                continue
            u = u.to(weights).reshape(ir.dim, *([angular.dim] * degree), -1)
            v = weights[:, offset : offset + u.shape[-1]]
            offset += u.shape[-1]
            axes = "ijkl"[:degree]
            equation = f"m{axes}p,npc," + ",".join(f"n{a}c" for a in axes) + "->nmc"
            terms.append(torch.einsum(equation, u, v, *factors[:degree].unbind()))
        blocks.append(sum(terms))
    assert offset == weights.size(1)
    reference = torch.cat(blocks, dim=1)
    torch.testing.assert_close(direct, reference)
    for y in (direct, reference):
        first = torch.autograd.grad(
            y.square().sum(), (factors, weights), create_graph=True
        )
        second = torch.autograd.grad(first[0].sum(), (factors, weights))
        if y is direct:
            derivatives = first, second
        else:
            torch.testing.assert_close(derivatives, (first, second))

    # MACE packs weights by output and descending degree.
    kwargs.update(
        num_channel=2, num_hidden_channel=None, irreps_in=o3.Irreps("2x0e+2x1o")
    )
    mace = PRODUCT["mace"](**kwargs).to(device)
    assert not isinstance(mace.linear_up, torch.nn.Identity)
    types = torch.tensor([0, 2, 1, 0, 1], device=device)
    with torch.no_grad():
        by_element = weights[:3]
        mace.weight.copy_(by_element)
        shared = module.product((factors[0],) * 4, by_element[types])
        expected = mace.product(factors[0].transpose(1, 2), mace.weight, types)
        torch.testing.assert_close(module.reshape(shared), expected)
        # Independent channel weights cannot affect another channel.
        one_channel = weights.detach().clone()
        one_channel[:, :, 1] = 0
        result = module.product(factors.unbind(), one_channel)
        torch.testing.assert_close(result[:, :, 0], direct[:, :, 0])
        assert result[:, :, 1].count_nonzero() == 0
    x = torch.randn(3, module.irreps_in.dim, device=device, requires_grad=True)
    z = types[:3]
    output = module(x, z, None, None)
    projected = module.linear_up(x)
    inputs = (
        projected[:, module.factor_index].reshape(3, 4, angular.dim, channels).unbind(1)
    )
    path_weights = module.gate(projected[:, module.gate_slice]).reshape(
        3, module.num_paths, channels
    )
    expected = module.linear(
        module.reshape(
            module.product(inputs, path_weights / module.path_counts[:, None])
        )
    )
    torch.testing.assert_close(output, expected)
    exported = torch.export.export(module, (x, z, None, None), strict=True)
    torch.testing.assert_close(exported.module()(x, z, None, None), output)


@pytest.mark.parametrize("correlation", [1, 2, 3])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("backend", ["eqx", "cue", "both"])
def test_mace_product(monkeypatch, correlation, agnostic, dtype, backend):
    from tace.models.spherical.symmetric_contraction import UuuSymmetricContraction

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if backend == "cue":
        pytest.importorskip("cuequivariance_torch")
    torch.set_default_dtype(dtype)
    kwargs = dict(
        layer=0,
        num_layers=1,
        num_elements=2,
        Lmax=1,
        lmax=1,
        num_channel=2,
        num_hidden_channel=(2 if correlation == 2 else 3) if agnostic else None,
        target_irreps=o3.Irreps("0e+1o"),
        irreps_in=o3.Irreps("2x0e+2x1o"),
        correlation=[correlation],
        l1l2=None,
        bias=True,
        nonlinear=None,
        agnostic=agnostic,
        parity=True,
    )
    monkeypatch.setenv("TACE_USE_EQX", "0")
    assert PRODUCT["mace"] is PRODUCT["symmetric_contraction"] is SymmetricContraction
    reference = PRODUCT["mace"](**kwargs).to(device=device, dtype=dtype)
    monkeypatch.setenv("TACE_USE_EQX", "0" if backend == "cue" else "1")
    monkeypatch.setenv("TACE_USE_CUE", "0" if backend == "eqx" else "1")
    module = SymmetricContraction(**kwargs).to(device=device, dtype=dtype)
    module.load_state_dict(reference.state_dict(), strict=True)
    assert not isinstance(module.linear_up, torch.nn.Identity)
    assert module.product.use_eqx == (backend != "cue")
    assert module.product.use_cue == (backend == "cue")
    assert reference.product.backend == "torch"
    dense = UuuSymmetricContraction(
        module.irreps_hidden,
        module.irreps_coefs_out,
        correlation,
        num_elements=1 if agnostic else 2,
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        offset = 0
        for part in dense.contractions:
            for weight in (part.weights_max, *part.weights):
                count = weight.shape[1]
                weight.copy_(module.weight[:, offset : offset + count])
                offset += count
        assert offset == module.weight.shape[1]

    x = torch.randn(4, module.irreps_in.dim, device=device, requires_grad=True)
    types = torch.tensor([0, 1, 0, 1], device=device)
    attrs = torch.nn.functional.one_hot(types, 2).to(dtype)
    sc = torch.randn(4, module.irreps_out.dim, device=device, requires_grad=True)
    batch = torch.tensor([0, 0, 1, 1], device=device)
    elements = torch.ones_like(attrs[:, :1]) if agnostic else attrs
    expected = module.linear(dense(module.reshape(module.linear_up(x)), elements)) + sc
    actual = module(x, types, sc, batch)
    tolerance = 3e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(module(x, types, sc, batch), actual, atol=0, rtol=0)
    derivatives = []
    for model in (reference, module):
        output = model(x, types, sc, batch)
        first = torch.autograd.grad(output.square().sum(), x, create_graph=True)[0]
        gradients = torch.autograd.grad(
            output.square().sum() + first.square().sum(),
            (x, sc, *model.parameters()),
        )
        derivatives.append((output, first, *gradients))
    for actual, expected in zip(*derivatives):
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)

    for sign in (1, -1):
        matrix = sign * o3.rand_matrix(dtype=dtype)
        rotation_in = module.irreps_in.D_from_matrix(matrix).to(device)
        rotation_out = module.irreps_out.D_from_matrix(matrix).to(device)
        torch.testing.assert_close(
            module(x @ rotation_in.T, types, sc @ rotation_out.T, batch),
            module(x, types, sc, batch) @ rotation_out.T,
            atol=tolerance,
            rtol=tolerance,
        )
    empty = module(x[:0], types[:0], sc[:0], batch[:0])
    assert empty.shape == (0, module.irreps_out.dim)
    if correlation == 3 and not agnostic and dtype == torch.float64:
        torch.compiler.reset()
        compiled = torch.compile(
            module, backend="aot_eager", fullgraph=True, dynamic=True
        )
        torch.testing.assert_close(
            compiled(x, types, sc, batch), module(x, types, sc, batch)
        )
        inputs = tuple(value.detach().cpu() for value in (x, types, sc, batch))
        torch.testing.assert_close(module.cpu()(*inputs), reference.cpu()(*inputs))


@pytest.mark.parametrize("degree,correlation", [(1, 1), (1, 2), (2, 3), (1, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("backend", ["torch", "cuda"])
def test_mace_official_contraction(monkeypatch, degree, correlation, dtype, backend):
    official = pytest.importorskip("mace.modules.symmetric_contraction")
    from tace.models.spherical.symmetric_contraction import U_matrix_real

    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    monkeypatch.setenv("TACE_USE_EQX", "1" if backend == "cuda" else "0")
    irreps = o3.Irreps([(2, ir) for _, ir in o3.Irreps.spherical_harmonics(degree)])
    module = SymmetricContraction(
        layer=0,
        num_layers=1,
        num_elements=2,
        Lmax=degree,
        lmax=degree,
        num_channel=2,
        target_irreps=o3.Irreps.spherical_harmonics(degree),
        irreps_in=irreps,
        correlation=[correlation],
        l1l2=None,
        bias=False,
        nonlinear=None,
        parity=True,
    ).to(device, dtype)
    reference = official.SymmetricContraction(
        irreps, irreps, correlation, num_elements=2, use_reduced_cg=False
    )
    coupling_irreps = o3.Irreps([(1, ir) for _, ir in irreps])
    for (_, ir), part in zip(irreps, reference.contractions):
        for order in range(1, correlation + 1):
            expected = part.U_tensors(order)
            actual = U_matrix_real(
                coupling_irreps, o3.Irreps([(1, ir)]), order, use_cueq_cg=False
            )[-1]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    reference = reference.to(device, dtype)
    parameters = [
        weight
        for part in reference.contractions
        for weight in (part.weights_max, *part.weights)
    ]
    with torch.no_grad():
        module.weight.copy_(torch.cat(parameters, dim=1))
    features = torch.randn(4, 2, coupling_irreps.dim, device=device, dtype=dtype)
    features = (features * 0.3).requires_grad_()
    types = torch.tensor([0, 1, 1, 0], device=device)
    attrs = torch.nn.functional.one_hot(types, 2).to(dtype)
    expected = reference(features, attrs)
    actual = module.product(features, module.weight, types)
    tolerance = 5e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    for _ in range(2):
        probe = torch.randn_like(actual)
        grad_actual = torch.autograd.grad(
            (actual * probe).sum(), (features, module.weight), create_graph=True
        )
        grad_expected = torch.autograd.grad(
            (expected * probe).sum(), (features, *parameters), create_graph=True
        )
        actual = torch.cat([value.flatten() for value in grad_actual])
        expected = torch.cat(
            [grad_expected[0].flatten(), torch.cat(grad_expected[1:], dim=1).flatten()]
        )
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("l1l2", ["<", "<=", ">", ">=", "==", "!="])
def test_mace_product_rejects_path_selection(l1l2):
    with pytest.raises(
        NotImplementedError, match="does not support explicit path selection"
    ):
        SymmetricContraction(
            layer=0,
            num_layers=1,
            num_elements=2,
            Lmax=1,
            lmax=1,
            num_channel=2,
            target_irreps=o3.Irreps("0e+1o"),
            irreps_in=o3.Irreps("2x0e+2x1o"),
            correlation=[3],
            l1l2=l1l2,
            bias=True,
            nonlinear=None,
            parity=True,
        )


@pytest.mark.parametrize("correlation", [1, 2, 3])
@pytest.mark.parametrize("agnostic", [False, True])
@pytest.mark.parametrize("num_nodes", [0, 4])
def test_standard_product_matches_extended_path(
    monkeypatch, correlation, agnostic, num_nodes
):
    monkeypatch.setenv("TACE_USE_EQX", "0")
    kwargs = dict(
        layer=0,
        num_layers=1,
        num_elements=2,
        Lmax=1,
        lmax=1,
        num_channel=2,
        target_irreps=o3.Irreps("0e+1o"),
        irreps_in=o3.Irreps("2x0e+2x1o"),
        correlation=[correlation],
        l1l2=None,
        bias=True,
        nonlinear=None,
        agnostic=agnostic,
        parity=True,
        stochastic_depth=0.2 if num_nodes else 0.0,
        use_first_dropout=True,
    )
    actual = FullyConnectedSymmetricContraction(**kwargs)
    reference = BilinearACE(**kwargs)
    reference.load_state_dict(actual.state_dict(), strict=True)
    assert actual.state_dict().keys() == reference.state_dict().keys()
    x = torch.randn(num_nodes, 8, requires_grad=True)
    attrs = torch.rand(num_nodes, 2)
    sc = torch.randn(num_nodes, actual.irreps_out.dim, requires_grad=True)
    batch = torch.arange(num_nodes) // 2
    for training in (False, True):
        outputs, gradients = [], []
        for model in (actual, reference):
            model.train(training)
            torch.manual_seed(7)
            output = model(x, attrs.argmax(-1), sc, batch)
            outputs.append(output)
            first = torch.autograd.grad(output.square().sum(), x, create_graph=True)[0]
            gradients.append(
                torch.autograd.grad(
                    output.square().sum() + first.square().sum(),
                    (x, sc, *model.parameters()),
                    allow_unused=True,
                )
            )
        torch.testing.assert_close(*outputs, atol=0, rtol=0)
        for a, b in zip(*gradients):
            if a is None:
                assert b is None
            else:
                torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("correlation", [2, 3, 4, 6, 8])
def test_product_supports_higher_correlation(monkeypatch, correlation):
    model = make_product("2x1o", correlation, nonlinear=None)
    features = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    out = model(
        features,
        torch.zeros(3, dtype=torch.long),
        None,
        torch.zeros(3, dtype=torch.long),
    )
    assert out.shape == (3, 2)
    assert torch.isfinite(out).all()
    # Even self powers of one vector have only even degrees, odd powers only odd.
    for nu, ace in enumerate(model.aces, 2):
        assert all(ir.l % 2 == nu % 2 for _, ir in ace.irreps_out)
    if correlation % 2 == 0:
        assert model.aces[-1].instructions
        grad = torch.autograd.grad(out.square().sum(), features, create_graph=True)[0]
        assert torch.isfinite(
            torch.autograd.grad(grad.square().sum(), features)[0]
        ).all()


@pytest.mark.parametrize("irreps", ["2x0e", "2x1e"])
def test_product_without_polar_vectors_and_with_empty_paths(monkeypatch, irreps):
    model = make_product(irreps, 3, nonlinear=None)
    features = torch.randn(3, model.irreps_in.dim, dtype=torch.float64)
    out = model(
        features,
        torch.zeros(3, dtype=torch.long),
        None,
        torch.zeros(3, dtype=torch.long),
    )
    assert out.shape == (3, 2)
    assert torch.isfinite(out).all()
    if irreps == "2x1e":
        assert not model.aces[-1].instructions


def test_independent_glu_inputs_keep_antisymmetric_paths(monkeypatch):
    # An axial vector output can contain the cross product of two independent
    # vector fields. Do not use the self-product mask for a bilinear gate.
    model = BilinearACE(
        layer=0,
        num_layers=1,
        num_elements=1,
        Lmax=1,
        lmax=1,
        num_channel=2,
        target_irreps=o3.Irreps("1e"),
        irreps_in=o3.Irreps("2x1o"),
        correlation=[2],
        l1l2=None,
        bias=False,
        nonlinear="bilinear_gate",
        parity=True,
    )
    ace = model.aces[0]
    assert any(
        i == j == 0 and ace.irreps_out[k].ir.l == 1
        for i, j, k, _, _ in ace.instructions
    )


def test_time_reversal_labels_preserved(monkeypatch):
    if not hasattr(o3.Irrep("0e"), "t"):
        pytest.skip("Time-reversal e3nn is not installed")
    base = o3.Irreps("1eo+1ee+0ee")
    symmetric_paths = SymmetricProductPaths(base)
    irreps_in = base
    for _ in range(3):
        instructions, irreps_out = generate_paths(
            product_irreps(irreps_in, base, 2),
            irreps_in,
            base,
            e3nn_mode="uuu",
        )
        paths, out = symmetric_paths.filter(instructions, irreps_out, base)
        for i, j, k, _, _ in paths:
            assert out[k].ir.p == irreps_in[i].ir.p * base[j].ir.p
            assert out[k].ir.t == irreps_in[i].ir.t * base[j].ir.t
        # Equal l with opposite time labels denotes independent fields.
        if irreps_in == base:
            assert any(
                i == 0 and j == 1 and out[k].ir.l == 1 for i, j, k, _, _ in paths
            )
        irreps_in = out

    model = make_product("2x1eo", 4, nonlinear=None, use_time_reversal=True)
    for nu, ace in enumerate(model.aces, 2):
        assert ace.instructions
        assert all(ir.t == (-1) ** nu for _, ir in ace.irreps_out)
    features = torch.randn(3, model.irreps_in.dim, requires_grad=True)
    out = model(
        features,
        torch.zeros(3, dtype=torch.long),
        None,
        torch.zeros(3, dtype=torch.long),
    )
    assert torch.isfinite(torch.autograd.grad(out.square().sum(), features)[0]).all()


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_wigner_6j_recoupling_coefficient():
    assert wigner_6j(1, 1, 1, 1, 1, 1) == pytest.approx(1.0 / 2.0)


@pytest.mark.parametrize("shared_weights", [False, True])
def test_uvu_tensor_product_oeq_matches_e3nn(shared_weights, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("OEQ requires CUDA")
    pytest.importorskip("openequivariance")
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)

    irreps_in1 = o3.Irreps("2x0e + 2x1o")
    irreps_in2 = o3.Irreps("1x1e")
    irreps_out = o3.Irreps("2x1e + 2x0o + 2x1o + 2x2o")
    instructions = [
        (0, 0, 0, "uvu", True, 1.0),
        (1, 0, 1, "uvu", True, 1.0),
        (1, 0, 2, "uvu", True, 1.0),
        (1, 0, 3, "uvu", True, 1.0),
    ]

    monkeypatch.setenv("TACE_USE_OEQ", "0")
    reference = UvuTensorProduct(
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions,
        shared_weights=shared_weights,
    ).to(DEVICE)
    monkeypatch.setenv("TACE_USE_OEQ", "1")
    actual = UvuTensorProduct(
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions,
        shared_weights=shared_weights,
    ).to(DEVICE)
    assert actual.use_oeq
    assert hasattr(actual, "fused_tp")
    assert not hasattr(reference, "fused_tp")

    num_nodes = 7
    x = torch.randn(num_nodes, irreps_in1.dim, device=DEVICE, requires_grad=True)
    y = torch.randn(num_nodes, irreps_in2.dim, device=DEVICE, requires_grad=True)
    weight_shape = (
        (reference.weight_numel,)
        if shared_weights
        else (num_nodes, reference.weight_numel)
    )
    weights = torch.randn(*weight_shape, device=DEVICE, requires_grad=True)

    expected = reference(x, y, weights)
    observed = actual(x, y, weights)
    torch.testing.assert_close(observed, expected, atol=2.0e-12, rtol=2.0e-12)

    grad_output = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(
        (expected * grad_output).sum(), (x, y, weights), retain_graph=True
    )
    observed_grads = torch.autograd.grad(
        (observed * grad_output).sum(), (x, y, weights)
    )
    for observed_grad, expected_grad in zip(observed_grads, expected_grads):
        torch.testing.assert_close(
            observed_grad,
            expected_grad,
            atol=3.0e-12,
            rtol=3.0e-12,
        )


def _build_tensor_product(*, parity=True):
    irreps_edge_attrs = o3.Irreps.spherical_harmonics(2, p=-1)
    if parity:
        irreps_node_feats = o3.Irreps("2x0e + 2x1o + 2x1e")
        irreps_out = o3.Irreps("2x0e + 2x0o + 2x1e + 2x1o + 2x2e + 2x2o")
        extra_irreps = o3.Irreps("0o + 0e + 1o + 1e + 2o + 2e")
    else:
        irreps_node_feats = o3.Irreps("2x0e + 2x1o + 2x2e")
        irreps_out = irreps_node_feats
        extra_irreps = irreps_edge_attrs
    module = O3Wigner6jTensorProductConv(
        irreps_node_feats,
        irreps_edge_attrs,
        irreps_out,
        extra_irreps_node_attrs=extra_irreps,
        register_reference=True,
    )
    return module.to(DEVICE)


def _random_inputs(module, *, requires_grad=False, num_nodes=5, num_edges=11):
    edge_index = (
        torch.randint(num_nodes, (2, num_edges), device=DEVICE)
        if num_edges
        else torch.empty(2, 0, dtype=torch.int64, device=DEVICE)
    )
    node_feats = torch.randn(
        num_nodes,
        module.irreps_node_feats.dim,
        device=DEVICE,
        requires_grad=requires_grad,
    )
    edge_attrs = torch.randn(
        num_edges,
        module.irreps_edge_attrs.dim,
        device=DEVICE,
        requires_grad=requires_grad,
    )
    extra_node_attrs = torch.randn(
        num_nodes,
        module.extra_irreps_node_attrs.dim,
        device=DEVICE,
        requires_grad=requires_grad,
    )
    edge_weights = torch.randn(
        num_edges,
        module.edge_weight_numel,
        device=DEVICE,
        requires_grad=requires_grad,
    )
    extra_weights = torch.randn(
        num_edges,
        module.extra_weight_numel,
        device=DEVICE,
        requires_grad=requires_grad,
    )
    return (
        node_feats,
        edge_attrs,
        extra_node_attrs,
        edge_weights,
        extra_weights,
        edge_index,
    )


@pytest.mark.parametrize("improper", [False, True])
def test_wigner6j_matches_reference_gradients_and_o3(improper):
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    module = _build_tensor_product()
    assert {"node_tp", "edge_tp"}.issubset(dict(module.named_children()))
    node_tp = module.node_tp
    assert node_tp.irreps_out == node_tp.irreps_out.sort().irreps
    if not node_tp.use_oeq:
        for tp in (node_tp.tp, module.edge_tp.tp):
            forward = tp._compiled_main_left_right
            if isinstance(forward, torch.fx.GraphModule):
                assert any(
                    node.op == "call_function" and node.target is torch.split
                    for node in forward.graph.nodes
                )
    couplings = [
        (ins.i_in1, ins.i_in2, node_tp.irreps_out[ins.i_out].ir)
        for ins in node_tp.instructions
    ]
    assert len(couplings) == len(set(couplings))
    assert len(couplings) < len(module.edge_tp.instructions)
    assert node_tp.shared_weights
    assert module.edge_weight_numel == module.reference_node_edge_tp.weight_numel
    assert module.extra_weight_numel == module.reference_edge_edge_tp.weight_numel
    state = module.state_dict()
    # The old node TP stored one output per recoupling term, before sharing.
    old_intermediate_dim = sum(
        node_tp.irreps_out[ins[0]].dim for ins in module.edge_tp.instructions
    )
    state["node_tp.tp.output_mask"] = torch.ones(old_intermediate_dim)
    module.load_state_dict(state, strict=True)
    assert module.node_tp.tp.output_mask.numel() == node_tp.irreps_out.dim
    inputs = _random_inputs(module, requires_grad=True)

    recoupled = module(*inputs)
    reference = module.forward_reference(*inputs)
    torch.testing.assert_close(recoupled, reference, atol=2.0e-12, rtol=2.0e-12)

    grad_output = torch.randn_like(recoupled)
    differentiable_inputs = inputs[:-1]
    recoupled_grads = torch.autograd.grad(
        (recoupled * grad_output).sum(),
        differentiable_inputs,
        create_graph=True,
    )
    reference_grads = torch.autograd.grad(
        (reference * grad_output).sum(),
        differentiable_inputs,
        create_graph=True,
    )
    for recoupled_grad, reference_grad in zip(recoupled_grads, reference_grads):
        torch.testing.assert_close(
            recoupled_grad,
            reference_grad,
            atol=3.0e-12,
            rtol=3.0e-12,
        )

    directions = [torch.randn_like(value) for value in differentiable_inputs]
    recoupled_second_grads = torch.autograd.grad(
        sum(
            (grad * direction).sum()
            for grad, direction in zip(recoupled_grads, directions)
        ),
        differentiable_inputs,
    )
    reference_second_grads = torch.autograd.grad(
        sum(
            (grad * direction).sum()
            for grad, direction in zip(reference_grads, directions)
        ),
        differentiable_inputs,
    )
    for observed, expected in zip(recoupled_second_grads, reference_second_grads):
        torch.testing.assert_close(observed, expected, atol=2.0e-11, rtol=2.0e-11)

    node_feats, edge_attrs, extra_node_attrs, edge_weights, extra_weights, _ = inputs
    rotation = o3.rand_matrix(dtype=torch.float64)
    if improper:
        rotation = -rotation
    node_rotation = module.irreps_node_feats.D_from_matrix(rotation).to(DEVICE)
    edge_rotation = module.irreps_edge_attrs.D_from_matrix(rotation).to(DEVICE)
    extra_rotation = module.extra_irreps_node_attrs.D_from_matrix(rotation).to(DEVICE)
    output_rotation = module.irreps_out.D_from_matrix(rotation).to(DEVICE)
    rotated_inputs = (
        node_feats @ node_rotation.T,
        edge_attrs @ edge_rotation.T,
        extra_node_attrs @ extra_rotation.T,
        edge_weights,
        extra_weights,
        inputs[-1],
    )

    rotated_output = module(*rotated_inputs)
    expected = recoupled @ output_rotation.T
    torch.testing.assert_close(
        rotated_output,
        expected,
        atol=3.0e-11,
        rtol=3.0e-11,
    )


def test_wigner6j_repeated_irreps_remain_independent():
    torch.manual_seed(1)
    torch.set_default_dtype(torch.float64)
    module = O3Wigner6jTensorProductConv(
        "2x1o + 3x1o",
        "0e + 1o",
        "0o + 1e + 1o + 2e + 2o",
        "1e + 1e",
        l1l2="==",
        register_reference=True,
    ).to(DEVICE)
    inputs = _random_inputs(module, requires_grad=True)
    observed = module(*inputs)
    expected = module.forward_reference(*inputs)
    torch.testing.assert_close(observed, expected, atol=2.0e-12, rtol=2.0e-12)
    probe = torch.randn_like(expected)
    observed_grads = torch.autograd.grad((observed * probe).sum(), inputs[:-1])
    expected_grads = torch.autograd.grad((expected * probe).sum(), inputs[:-1])
    for observed, expected in zip(observed_grads, expected_grads):
        torch.testing.assert_close(observed, expected, atol=3.0e-12, rtol=3.0e-12)


@pytest.mark.parametrize("method", ["forward", "forward_reference"])
def test_wigner6j_requires_edge_weights(method):
    module = O3Wigner6jTensorProductConv(
        "2x0e", "0e", "0e", "0e", register_reference=True
    ).to(DEVICE)
    inputs = list(_random_inputs(module, num_nodes=3, num_edges=5))
    inputs[4] = inputs[4][:3]
    with pytest.raises(ValueError, match="one row per graph edge"):
        getattr(module, method)(*inputs)


def test_wigner6j_export_preserves_split_inputs():
    module = O3Wigner6jTensorProductConv(
        "2x0e + 2x1o",
        "0e + 1o",
        "0e + 1o",
        "0e + 1e",
    ).to(DEVICE)
    inputs = _random_inputs(module, requires_grad=True)
    exported = torch.export.export(module, inputs, strict=True).module()
    expected = module(*inputs)
    observed = exported(*inputs)
    torch.testing.assert_close(observed, expected)
    expected_grads = torch.autograd.grad(expected.sum(), inputs[:-1])
    observed_grads = torch.autograd.grad(observed.sum(), inputs[:-1])
    for observed, expected in zip(observed_grads, expected_grads):
        torch.testing.assert_close(observed, expected)


@pytest.mark.parametrize("num_nodes", [0, 3])
def test_wigner6j_empty_edges(num_nodes):
    module = O3Wigner6jTensorProductConv(
        "2x0e + 2x1o",
        "0e + 1o",
        "0e + 1o",
        "0e + 1e",
        register_reference=True,
    ).to(DEVICE)
    inputs = _random_inputs(
        module, num_nodes=num_nodes, num_edges=0, requires_grad=True
    )
    observed = module(*inputs)
    expected = module.forward_reference(*inputs)
    assert observed.shape == (num_nodes, module.irreps_out.dim)
    torch.testing.assert_close(observed, expected)
    observed_grads = torch.autograd.grad(observed.sum(), inputs[:-1])
    expected_grads = torch.autograd.grad(expected.sum(), inputs[:-1])
    for observed, expected in zip(observed_grads, expected_grads):
        torch.testing.assert_close(observed, expected)


@pytest.mark.parametrize("parity", [False, True])
def test_wigner6j_oeq_matches_reference(parity, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("OEQ requires CUDA")
    pytest.importorskip("openequivariance")
    torch.manual_seed(2)
    torch.set_default_dtype(torch.float64)
    monkeypatch.setenv("TACE_USE_CUE", "0")
    monkeypatch.setenv("TACE_USE_OEQ", "0")
    native = _build_tensor_product(parity=parity)
    monkeypatch.setenv("TACE_USE_OEQ", "1")
    module = _build_tensor_product(parity=parity)
    assert module.node_tp.use_oeq
    assert module.edge_tp.use_oeq
    assert module.irreps_out == native.irreps_out
    assert module.edge_weight_numel == native.edge_weight_numel
    assert module.extra_weight_numel == native.extra_weight_numel
    for name in ("node_tp", "edge_tp"):
        assert getattr(module, name).instructions == getattr(native, name).instructions
    assert dict(module.named_parameters()) == dict(native.named_parameters()) == {}
    inputs = _random_inputs(module, requires_grad=True)
    observed = module(*inputs)
    expected = module.forward_reference(*inputs)
    torch.testing.assert_close(observed, expected, atol=3.0e-12, rtol=3.0e-12)
    torch.testing.assert_close(observed, native(*inputs), atol=3.0e-12, rtol=3.0e-12)
    probe = torch.randn_like(expected)
    observed_grads = torch.autograd.grad(
        (observed * probe).sum(), inputs[:-1], create_graph=True
    )
    expected_grads = torch.autograd.grad(
        (expected * probe).sum(), inputs[:-1], create_graph=True
    )
    for observed, expected in zip(observed_grads, expected_grads):
        torch.testing.assert_close(observed, expected, atol=5.0e-12, rtol=5.0e-12)
    directions = [torch.randn_like(value) for value in inputs[:-1]]
    observed_second = torch.autograd.grad(
        sum(
            (grad * direction).sum()
            for grad, direction in zip(observed_grads, directions)
        ),
        inputs[:-1],
    )
    expected_second = torch.autograd.grad(
        sum(
            (grad * direction).sum()
            for grad, direction in zip(expected_grads, directions)
        ),
        inputs[:-1],
    )
    for observed, expected in zip(observed_second, expected_second):
        torch.testing.assert_close(observed, expected, atol=3.0e-11, rtol=3.0e-11)


@pytest.mark.skipif(
    not supports_time_reversal(),
    reason="the installed e3nn does not represent time-reversal parity",
)
def test_wigner6j_matches_reference_and_time_reversal():
    node_irreps = o3.Irreps("2x0ee + 2x1eo")
    edge_irreps = spherical_harmonics_irreps(1, p=-1)
    magnetic_irreps = spherical_harmonics_irreps(
        1,
        p=1,
        time_reversal=-1,
    )
    intermediate_irreps = to_possible_tp_irreps(
        node_irreps,
        edge_irreps,
        parity=True,
        lmax=2,
    )
    output_irreps = to_possible_tp_irreps(
        intermediate_irreps, magnetic_irreps, parity=True, lmax=1
    )
    output_irreps = (output_irreps * 2).sort().irreps.simplify()
    tensor_product = O3Wigner6jTensorProductConv(
        node_irreps,
        edge_irreps,
        output_irreps,
        magnetic_irreps,
        register_reference=True,
    )
    assert (
        tensor_product.edge_tp.irreps_out
        == tensor_product.reference_edge_edge_tp.irreps_out
        == tensor_product.irreps_out
    )

    num_nodes = 4
    num_edges = 7
    edge_index = torch.randint(num_nodes, (2, num_edges))
    node_features = torch.randn(num_nodes, node_irreps.dim)
    edge_features = torch.randn(num_edges, edge_irreps.dim)
    magnetic_features = torch.randn(num_nodes, magnetic_irreps.dim)
    edge_weights = torch.randn(num_edges, tensor_product.edge_weight_numel)
    magnetic_weights = torch.randn(num_edges, tensor_product.extra_weight_numel)

    def reverse(features, irreps):
        matrix = irreps.D_from_matrix(
            -torch.eye(3),
            parity=False,
            time_reversal=True,
        )
        return features @ matrix.T

    output = tensor_product(
        node_features,
        edge_features,
        magnetic_features,
        edge_weights,
        magnetic_weights,
        edge_index,
    )
    reference = tensor_product.forward_reference(
        node_features,
        edge_features,
        magnetic_features,
        edge_weights,
        magnetic_weights,
        edge_index,
    )
    torch.testing.assert_close(output, reference)
    observed = tensor_product(
        reverse(node_features, node_irreps),
        reverse(edge_features, edge_irreps),
        reverse(magnetic_features, magnetic_irreps),
        edge_weights,
        magnetic_weights,
        edge_index,
    )
    torch.testing.assert_close(
        observed,
        reverse(output, tensor_product.irreps_out),
    )


@pytest.mark.skipif(
    not supports_time_reversal(),
    reason="the installed e3nn does not represent time-reversal parity",
)
@pytest.mark.parametrize(
    ("kernel", "environment"),
    [("CUE", "TACE_USE_CUE"), ("OEQ", "TACE_USE_OEQ")],
)
def test_time_reversal_wigner6j_rejects_scatter_acceleration(
    monkeypatch,
    kernel,
    environment,
):
    for variable in ("TACE_USE_CUE", "TACE_USE_OEQ"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv(environment, "1")
    with pytest.raises(ValueError, match=f"{kernel} does not support"):
        O3Wigner6jTensorProductConv(
            o3.Irreps("2x0ee + 2x1eo"),
            spherical_harmonics_irreps(1, p=-1),
            o3.Irreps("2x0ee + 2x1eo"),
            spherical_harmonics_irreps(1, p=1, time_reversal=-1),
        )


def test_tece_expert_policy():
    from tace.models.spherical.default import DEFAULT_MODEL_CONFIG, check_model_config
    from tace.models.spherical.inter import INTERACTION

    for key in ("num_expert", "num_channel_per_expert", "use_shared_expert"):
        assert key not in DEFAULT_MODEL_CONFIG["product_basis"]
        with pytest.raises(
            ValueError, match=f"product_basis.{key} is not configurable"
        ):
            check_model_config({"product_basis": {key: getattr(BilinearMoEACE, key)}})
    for geometric in ("cgtp", "o2_cgtp", "co3"):
        layers = [INTERACTION[geometric], INTERACTION["attn"]] * 4
        assert BilinearMoEACE.matches_stack(layers, 64, 4, 4)
        assert not BilinearMoEACE.matches_stack(layers[:-2], 64, 4, 4)
    assert not BilinearMoEACE.matches_stack([INTERACTION["cgtp"]] * 8, 64, 4, 4)


@pytest.mark.parametrize("matrix", ["0", "1"])
@pytest.mark.parametrize(
    "product,agnostic",
    [(BilinearACE, False), (BilinearMoEACE, False), (BilinearACE, True)],
)
def test_bilinear_product_integration(monkeypatch, matrix, product, agnostic):
    from tace.models.linear import switch_e3nn_weight_layout

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def build(enabled):
        monkeypatch.setenv("TACE_USE_EQX", str(int(enabled)))
        layer = (
            product(
                layer=0,
                num_layers=1,
                num_elements=2,
                Lmax=1,
                lmax=1,
                num_channel=4,
                target_irreps=o3.Irreps("0e+1o"),
                irreps_in=o3.Irreps("4x0e+4x1o"),
                correlation=[2],
                l1l2=None,
                bias=True,
                nonlinear="bilinear_gate",
                parity=True,
                agnostic=agnostic,
            )
            .double()
            .to(device)
        )
        return switch_e3nn_weight_layout(layer, "matrix" if matrix == "1" else "flat")

    model, reference = build(True), build(False)
    if product is BilinearMoEACE:
        assert model.num_expert == 8 and model.num_channel_per_expert == 32
        assert model.num_hidden_channel == 256 and model.use_shared_expert
    else:
        assert model.num_hidden_channel == 4 and not model.use_shared_expert
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "bias" in name:
                p.normal_()
    reference.load_state_dict(model.state_dict(), strict=True)
    assert not hasattr(model, "eqx_ace")
    x = torch.randn(3, 16, device=device, dtype=torch.float64, requires_grad=True)
    types = torch.tensor([0, 1, 1], device=device)
    batch = torch.zeros(3, device=device, dtype=torch.long)
    actual, expected = [m(x, types, None, batch) for m in (model, reference)]
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    gradients = [
        torch.autograd.grad(y.square().sum(), (x, *m.parameters()), create_graph=True)
        for y, m in ((actual, model), (expected, reference))
    ]
    for a, b in zip(*gradients):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
    # A loss on input derivatives exercises force-training parameter gradients.
    second = [
        torch.autograd.grad(
            g[0].square().sum(), tuple(m.parameters()), allow_unused=True
        )
        for g, m in zip(gradients, (model, reference))
    ]
    for a, b in zip(*second):
        if a is not None:
            torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-8)
    assert model.state_dict().keys() == reference.state_dict().keys()


@pytest.mark.parametrize("correlation", [2, 3, 4])
@pytest.mark.parametrize("kind", ["cgtp", "nl_cgtp"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_independent_product_paths(monkeypatch, correlation, kind, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    kwargs = dict(
        layer=0,
        num_layers=2,
        num_elements=2,
        Lmax=2,
        lmax=2,
        num_channel=2,
        target_irreps=o3.Irreps("0e+1o+2e"),
        irreps_in=o3.Irreps("2x0e+2x1o+2x2e"),
        correlation=[correlation] * 2,
        l1l2=None,
        agnostic=True,
        parity=False,
    )
    monkeypatch.setenv("TACE_USE_EQX", "0")
    full = PRODUCT[kind](**kwargs)
    reference = PRODUCT[kind](**kwargs, use_reduced_path=True).to(device)
    selected = [tp.instructions for tp in reference.aces]
    assert sum(p.numel() for p in reference.parameters()) < sum(
        p.numel() for p in full.parameters()
    )
    cgtp = FullyConnectedSymmetricContraction(**kwargs, use_reduced_path=True)
    assert selected == [tp.instructions for tp in cgtp.aces]
    with pytest.raises(ValueError, match="cannot be combined"):
        PRODUCT[kind](**kwargs, use_reduced_path=True, instructions=())
    monkeypatch.setenv("TACE_USE_EQX", "1")
    module = PRODUCT[kind](**kwargs, use_reduced_path=True).to(device)
    module.load_state_dict(reference.state_dict(), strict=True)
    assert selected == [tp.instructions for tp in module.aces]
    x = (0.2 * torch.randn(3, reference.irreps_in.dim, device=device)).requires_grad_()
    types = torch.tensor([0, 1, 0], device=device)
    batch = torch.zeros_like(types)

    def derivatives(model):
        y = model(x, types, None, batch)
        inputs = (x, *model.parameters())
        first = torch.autograd.grad(
            y.square().sum(), inputs, create_graph=True, allow_unused=True
        )
        second = torch.autograd.grad(first[0].square().sum(), inputs, allow_unused=True)
        return y, first, second

    expected = derivatives(reference)
    actual = derivatives(module)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-8)
    rotation = -o3.rand_matrix()
    transformed = module(
        x @ module.irreps_in.D_from_matrix(rotation).to(x).T, types, None, batch
    )
    torch.testing.assert_close(
        transformed, actual[0] @ module.irreps_out.D_from_matrix(rotation).to(x).T
    )
