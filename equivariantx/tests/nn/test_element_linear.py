import pytest
import torch
from e3nn import o3

from equivariantx import co3, o2
from equivariantx import o3 as eqx_o3
from equivariantx.ops import config
from equivariantx.ops.compiler import compile_and_package
from equivariantx.tests.o2.testing import _transform
from equivariantx.utils import atomic_number, element_mapping
from equivariantx.utils.module import copy_model


def test_element_table_keys():
    from ase.data import chemical_symbols

    for z, symbol in enumerate(chemical_symbols[1:], start=1):
        assert atomic_number(symbol) == atomic_number(z) == atomic_number(str(z)) == z
    assert element_mapping({"He": 0.4, 8: 1.0}) == {2: 0.4, 8: 1.0}
    for invalid in ("he", "HE", "X", " He", -1, 0, 119, True, 2.0):
        with pytest.raises(ValueError, match="Unknown chemical element"):
            element_mapping({invalid: 1.0})
    with pytest.raises(ValueError, match="Duplicate element"):
        element_mapping({2: 1.0, "He": 0.4})


@pytest.mark.parametrize("mode", ["single", "pair"])
def test_element_linear_autocast(mode, device):
    linear = o2.Linear(
        "3x0e+3x1m", "2x0e+2x1m", internal_weights=False, shared_weights=False
    ).to(device=device, dtype=torch.float32)
    layer = o2.ElementLinear(linear, backend="torch", element_mode=mode)
    x = torch.randn(
        9,
        linear.irreps_in.dim,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    shape = (3, 3, linear.weight_numel) if mode == "pair" else (3, linear.weight_numel)
    weight = torch.randn(*shape, device=device, dtype=torch.float32, requires_grad=True)
    source = torch.arange(9, device=device) % 3
    target = source.roll(1) if mode == "pair" else None
    with pytest.raises(TypeError, match="float32 or float64"):
        layer(x, weight, source, target)
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        with pytest.raises(TypeError, match="autocast"):
            layer(x.float(), weight, source, target)
    if x.is_cuda:
        layer.backend = "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with pytest.raises(TypeError, match="autocast"):
                layer(x.float(), weight, source, target)


def test_element_linear_parameters():
    linear = o2.Linear("0e", "0e")
    layer = o2.ElementLinear(linear, backend="torch")
    weight = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
    source = torch.tensor([0, 0, 1, 1])
    target = torch.tensor([0, 1, 0, 1])
    x = torch.ones(4, 1)
    torch.testing.assert_close(
        layer(x, weight, source, target), torch.arange(1.0, 5.0).reshape(4, 1)
    )
    torch.testing.assert_close(
        layer(x, weight, source - 2, target - 2), weight[source, target]
    )
    with pytest.raises(IndexError):
        layer(x, weight, source, target + 2)
    source = torch.tensor([0] * 16 + [0, 1, 1])
    target = torch.tensor([0] * 16 + [1, 0, 1])
    x = torch.ones(19, 1, requires_grad=True)
    weight.requires_grad_()
    actual, expected = layer(x, weight, source, target), x * weight[source, target]
    torch.testing.assert_close(actual, expected)
    for a, b in zip(
        torch.autograd.grad(actual.square().sum(), (x, weight)),
        torch.autograd.grad(expected.square().sum(), (x, weight)),
    ):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="target_type"):
        layer(x, weight, source)
    with pytest.raises(ValueError, match="Weights"):
        layer(x, weight.flatten(0, 1), source, target)
    biased = o2.ElementLinear(o2.Linear("0e", "0e", biases=True))
    with pytest.raises(ValueError, match="bias"):
        biased(x, weight, source, target)
    with pytest.raises(ValueError, match="Bias"):
        biased(x, weight, source, target, bias=weight[0])
    only_bias = o2.ElementLinear(o2.Linear("1m", "0e"), biases=True)
    actual = only_bias(x.expand(-1, 2), [], source, target, bias=weight)
    torch.testing.assert_close(actual, weight[source, target])
    with pytest.raises(ValueError, match="Bias"):
        layer(x, weight, source, target, bias=weight)


@pytest.mark.parametrize("space", ["o3", "co3", "o2", "co2"])
@pytest.mark.parametrize("experts", [1, 2])
@pytest.mark.parametrize("mode", ["single", "pair"])
def test_element_bias(space, experts, mode, device, double_precision):
    import equivariantx as eqx

    group = getattr(eqx, space)
    vector = "1o" if space.endswith("3") else "1m"
    # Two paths meet at block 0. Block 3 has only a bias.
    linear = group.Linear(
        "2x0e+0e",
        f"2x0e+{vector}+0e+0e",
        instructions=[(0, 0), (1, 0), (1, 2)],
        biases=[True, False, False, True],
        backend="torch",
        shared_weights=False,
        internal_weights=False,
    ).to(device)
    layer = (
        group.ElementLinear(linear, element_mode=mode)
        if experts == 1
        else group.MoEElementLinear(linear, experts, element_mode=mode)
    ).to(device)
    assert layer.bias_numel == 3
    assert repr(layer).endswith("bias=out[0, 3])")
    source = torch.tensor([0, 1, 0, 1, 0], device=device)
    target = torch.tensor([2, 0, 2, 1, 1], device=device) if mode == "pair" else None
    index = (source, target) if mode == "pair" else (source,)
    shape = (2, 3) if mode == "pair" else (2,)
    if experts > 1:
        shape += (experts,)
    x = torch.randn(5, layer.input_dim, device=device, requires_grad=True)
    w = torch.randn(*shape, layer.weight_numel, device=device, requires_grad=True)
    b = torch.randn(*shape, layer.bias_numel, device=device, requires_grad=True)
    actual = layer(x, w, source, target, bias=b)
    rows = torch.cat(
        [v.reshape(5, experts, -1) for v in x.split([2 * experts, experts], -1)], -1
    )
    ref = linear(
        rows.flatten(0, 1),
        w[index].reshape(-1, layer.weight_numel),
        b[index].reshape(-1, 3),
    )
    expected = torch.cat(
        [ref[:, s].reshape(5, -1) for s in linear.irreps_out.slices()], -1
    )
    for _ in range(2):
        torch.testing.assert_close(actual, expected)
        actual, expected = [
            torch.cat(
                [
                    d.flatten()
                    for d in torch.autograd.grad(
                        y.sin().sum(), (x, w, b), create_graph=True
                    )
                ]
            )
            for y in (actual, expected)
        ]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", ["single", "pair"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("expand_weights", [False, True])
def test_element_linear(backend, device, mode, dtype, expand_weights):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    linear = o2.Linear(
        "2x0ee+0ee+2x0oo+3x1me+2x1mo+2x3me",
        "3x0ee+2x0oo+2x1me+1me+2x1mo+2x3me+2me",
        internal_weights=False,
        shared_weights=False,
    ).to(device=device, dtype=dtype)
    module = o2.ElementLinear(linear, backend, element_mode=mode)
    assert not module.expand_weights
    module.expand_weights = expand_weights
    assert o2.ElementLinear(linear).element_mode == "pair"
    assert o2.ElementLinear(linear).backend == config.DEFAULT_BACKEND
    shape = (3, 4, linear.weight_numel) if mode == "pair" else (3, linear.weight_numel)
    weight = torch.randn(*shape, dtype=dtype, device=device, requires_grad=True)
    for count in (0, 7):
        x = torch.randn(
            linear.irreps_in.dim, count, dtype=dtype, device=device
        ).T.requires_grad_()
        source = (torch.arange(2 * count, device=device) % 3)[::2]
        target = torch.arange(count, device=device) % 4 if mode == "pair" else None
        actual = module(x, weight, source, target)
        selected = weight[source, target] if mode == "pair" else weight[source]
        expected = linear(x, selected)
        tolerance = 3e-5 if dtype == torch.float32 else 2e-11
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        for reflected, time_reversal in ((False, False), (True, False), (False, True)):
            torch.testing.assert_close(
                module(
                    _transform(x, linear.irreps_in, 0.37, reflected, time_reversal),
                    weight,
                    source,
                    target,
                ),
                _transform(actual, linear.irreps_out, 0.37, reflected, time_reversal),
                atol=tolerance,
                rtol=tolerance,
            )
        for _ in range(3):
            seed = torch.randn_like(actual)
            gradients = [
                torch.autograd.grad(
                    (y.sin() * seed).sum(), (x, weight), create_graph=True
                )
                for y in (actual, expected)
            ]
            for a, b in zip(*gradients):
                torch.testing.assert_close(a, b, atol=5 * tolerance, rtol=5 * tolerance)
            actual, expected = [
                torch.cat([g.flatten() for g in gs]) for gs in gradients
            ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU element schedules")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "space,experts,mode", [("o3", 1, "single"), ("o3", 2, "pair"), ("o2", 1, "pair")]
)
def test_single_table_element_linear(dtype, space, experts, mode):
    from torch.fx.experimental.proxy_tensor import make_fx

    if space == "o3":
        ir_in, ir_out = "3x0e+2x1o", "2x0e+0e+3x1o+2e"
        linear_cls = o3.Linear
        cls = eqx_o3.ElementLinear if experts == 1 else eqx_o3.MoEElementLinear
    else:
        ir_in, ir_out = "3x0e+2x1m", "2x0e+0e+3x1m+2m"
        linear_cls, cls = o2.Linear, o2.ElementLinear
    linear = linear_cls(ir_in, ir_out, internal_weights=False, shared_weights=False)
    module = cls(
        linear,
        backend="torch",
        element_mode=mode,
        **({} if experts == 1 else {"num_experts": experts}),
    )
    oracle = copy_model(module)
    oracle.expand_weights = True
    shape = (1,) if mode == "single" else (1, 1)
    w = torch.randn(
        *shape, experts, module.weight_numel, device="cuda", dtype=dtype
    ).requires_grad_()

    def joint(f, x, w, *ids):
        y = f(x, w, *ids)
        g = torch.autograd.grad(y.sin().sum(), (x, w), create_graph=True)
        h = torch.autograd.grad(sum(v.square().sum() for v in g), (x, w))
        return y, g, h

    traced = None
    # Keep the example row count distinct from all static dimensions: legacy
    # symbolic make_fx duck-sizes equal extents (the O(2) input width is 7).
    for n in (17, 23):
        x = torch.randn(
            module.input_dim, n, device="cuda", dtype=dtype
        ).T.requires_grad_()
        source = -(torch.arange(n, device="cuda") % 2)  # both legal indices: 0, -1
        ids = (source,) if mode == "single" else (source, source.flip(0))
        if traced is None:
            traced = make_fx(module, tracing_mode="symbolic")(x, w, *ids)
            assert torch.ops.aten.sort.default not in {
                n.target for n in traced.graph.nodes
            }
        expected = joint(oracle, x, w, *ids)
        for f in (module, traced):
            torch.testing.assert_close(
                joint(f, x, w, *ids),
                expected,
                atol=1e-4 if dtype == torch.float32 else 2e-11,
                rtol=1e-5 if dtype == torch.float32 else 2e-11,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU element schedules")
@pytest.mark.parametrize("experts", [1, 2])
def test_sparse_pair_table(experts, double_precision, monkeypatch):
    linear = o3.Linear(
        "3x0e+2x1o", "2x0e+0e+3x1o+2e", internal_weights=False, shared_weights=False
    )
    cls = eqx_o3.MoEElementLinear if experts > 1 else eqx_o3.ElementLinear
    module = cls(
        linear,
        backend="torch",
        element_mode="pair",
        **({"num_experts": experts} if experts > 1 else {}),
    )
    reference = copy_model(module)
    reference.expand_weights = True
    w = torch.randn(
        11, 13, experts, module.weight_numel, device="cuda", requires_grad=True
    )
    x = torch.randn(48, module.input_dim, device="cuda", requires_grad=True)
    row = torch.arange(len(x), device=x.device)
    monkeypatch.setattr(config, "ELEMENT_LINEAR_WORKSPACE", 1)
    for count in (1, 4, 48):
        keys = row % count
        args = (x, w, keys // 13, keys % 13)

        def joint(f):
            y = f(*args)
            e = y.sin().mean()
            (dx,) = torch.autograd.grad(e, x, create_graph=True)
            return y, dx, torch.autograd.grad(dx.square().sum() + e, w)[0]

        torch.testing.assert_close(
            joint(module), joint(reference), atol=2e-12, rtol=2e-12
        )
    types = torch.stack((row % 3, (row + 1) % 3))
    table, target = w[:3, :4], row % 4
    expected = torch.stack([reference(x, table, src, target) for src in types])
    for budget in (1, 1 << 24):
        monkeypatch.setattr(config, "ELEMENT_LINEAR_WORKSPACE", budget)
        actual = torch.vmap(lambda src: module(x, table, src, target))(types)
        torch.testing.assert_close(actual, expected)
    if experts == 1:
        source, target = row // 13, row % 13
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            captured = module(x, w, source, target)
        with torch.no_grad():
            target.zero_()
            graph.replay()
            torch.testing.assert_close(captured, reference(x, w, source, target))


@pytest.mark.parametrize("space,experts", [("o3", 1), ("o3", 2), ("co3", 1), ("o2", 1)])
@pytest.mark.parametrize("mode", ["single", "pair"])
@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_element_linear_compile(
    space, experts, mode, backend, device, double_precision
):
    from torch.fx.experimental.proxy_tensor import make_fx

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.compiler.reset()
    group = {"o3": eqx_o3, "co3": co3, "o2": o2}[space]
    linear_cls = o3.Linear if space == "o3" else group.Linear
    linear = linear_cls(
        "2x0e+0e+2x1m+2x2m" if space == "o2" else "2x0e+0e+2x1o+2x2e",
        "3x0e+2x1m+2m+3m" if space == "o2" else "3x0e+2x1o+1o+3o",
        internal_weights=False,
        shared_weights=False,
    ).to(device)
    cls = group.ElementLinear if experts == 1 else group.MoEElementLinear
    module = cls(
        linear,
        backend=backend,
        element_mode=mode,
        **({} if experts == 1 else {"num_experts": experts}),
    )
    reference = copy_model(module)
    reference.backend = "torch"
    reference.expand_weights = True
    compiled = torch.compile(module, backend="aot_eager", fullgraph=True, dynamic=True)
    shape = (3, 4) if mode == "pair" else (3,)
    weight = torch.randn(
        *shape, experts, linear.weight_numel, device=device, requires_grad=True
    )
    traced = None
    for count in (5, 9, 9, 0):
        features = torch.randn(
            module.input_dim, count, device=device
        ).T.requires_grad_()
        source = torch.randint(3, (count,), device=device)
        target = torch.randint(4, (count,), device=device) if mode == "pair" else None
        args = (features, weight, source, target)
        if traced is None:
            traced = make_fx(module, tracing_mode="symbolic")(*args)
        expected = reference(*args)
        for evaluate in (module, traced, compiled):
            actual = evaluate(*args)
            torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
            for a, b in zip(
                torch.autograd.grad(actual.square().sum(), (features, weight)),
                torch.autograd.grad(
                    expected.square().sum(), (features, weight), retain_graph=True
                ),
            ):
                torch.testing.assert_close(a, b, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    "channels,rows,dtype", [(64, 256, torch.float64), (128, 257, torch.float32)]
)
def test_moe_cpu_force_aoti_updates(
    tmp_path,
    monkeypatch,
    double_precision,
    dynamic,
    channels,
    rows,
    dtype,
    aoti_threads,
):
    import os
    import subprocess
    import sys

    from torch.fx.experimental.dynamic_spec import (
        ParamsSpec,
        ShapesSpec,
        ShapeVar,
        TensorSpec,
    )
    from torch.fx.experimental.proxy_tensor import make_fx

    from equivariantx.ops import config
    from equivariantx.ops.compiler import JointCSE
    from equivariantx.ops.torch.nn.element_linear import reference

    monkeypatch.setattr(config, "TORCH_REFERENCE", False)
    monkeypatch.setattr(config, "TORCH_GROUPED_LINEAR", True)
    module = eqx_o3.MoEElementLinear(
        o3.Linear(
            f"{channels}x0e+{channels}x1o",
            f"{channels}x0e+{channels}x1o",
            internal_weights=False,
            shared_weights=False,
        ),
        4,
        element_mode="pair",
    )
    features = (
        torch.randn(module.input_dim, rows, dtype=dtype).T * 0.1
    ).requires_grad_()
    weight = (
        torch.randn(module.weight_numel, 4, 4, 4, dtype=dtype).permute(1, 2, 3, 0) * 0.1
    ).requires_grad_()
    source = torch.arange(rows) % 4
    target = (torch.arange(rows) // 4) % 4

    def joint(function, x, w, source, target):
        prediction = function(x, w, source, target)
        energy = prediction.sin().sum() / (x.shape[0] + 1)
        force = -torch.autograd.grad(energy, x, create_graph=True)[0]
        loss = energy.square() + (force - 0.01).square().sum()
        return prediction, force, loss, torch.autograd.grad(loss, w)[0]

    options = {}
    if dynamic:
        count = ShapeVar("nodes", min=256, max=1024, optimization_hint=rows)
        options = {
            "tracing_mode": "fake",
            "dynamic_shapes": ShapesSpec(
                ParamsSpec(
                    {
                        "*args": [
                            TensorSpec((count, None)),
                            TensorSpec((None, None, None, None)),
                            TensorSpec((count,)),
                            TensorSpec((count,)),
                        ]
                    }
                )
            ),
        }
    graph = make_fx(lambda *args: joint(module, *args), **options)(
        features, weight, source, target
    )
    sorted_rows = [
        node.args[0].meta["val"].shape[0]
        for node in graph.graph.nodes
        if node.target == torch.ops.aten.sort.default
    ]
    if dynamic:
        assert len(sorted_rows) == 1 and str(sorted_rows[0]) == "4*u0"
    else:
        assert sorted_rows == [rows]
    inputs = tuple(value.detach() for value in (features, weight, source, target))
    shapes = None
    if dynamic:
        count = torch.export.Dim("nodes", min=256, max=1024)
        shapes = ({0: count}, {}, {0: count}, {0: count})
    exported = torch.export.export(graph, inputs, dynamic_shapes=shapes, strict=True)
    package = tmp_path / "moe.pt2"
    compile_and_package(
        exported,
        package_path=str(package),
        inductor_configs={"joint_custom_pre_pass": JointCSE()},
    )

    parameter = torch.nn.Parameter(weight.detach().clone())
    cases = []
    for step, count in enumerate((256, 511, 1024) if dynamic else (rows,) * 3):
        case_features = (
            features
            if count == rows
            else (
                torch.randn(module.input_dim, count, dtype=dtype).T * 0.1
            ).requires_grad_()
        )
        sources = torch.arange(count) % 4
        targets = (torch.arange(count) // 4) % 4
        if step == 1:
            sources = torch.zeros_like(sources)
        elif step == 2:
            sources, targets = sources.roll(3), targets.roll(7)
        values = joint(
            lambda *args: reference(module, *args),
            case_features.double(),
            parameter.double(),
            sources,
            targets,
        )
        expected = tuple(value.detach().clone() for value in values)
        parameter.grad = values[-1].to(parameter)
        torch.nn.utils.clip_grad_norm_([parameter], 0.05, foreach=True)
        with torch.no_grad():
            parameter.add_(parameter.grad, alpha=-0.01)
        cases.append(
            {
                "features": case_features.detach(),
                "source": sources,
                "target": targets,
                "expected": expected,
                "updated": parameter.detach().clone(),
            }
        )
    data = tmp_path / "cases.pt"
    torch.save(
        {"inputs": inputs, "cases": cases, "dynamic": dynamic, "rows": rows}, data
    )
    script = """
import sys
import torch
torch.set_num_threads(int(sys.argv[3]))
print('Loading AOTI package', flush=True)
runner = torch._inductor.aoti_load_package(sys.argv[1], run_single_threaded=True)
print('Checking AOTI gradients and updates', flush=True)
data = torch.load(sys.argv[2], weights_only=True)
x, w, _, _ = data['inputs']
parameter = torch.nn.Parameter(w.clone())
atol, rtol = (3e-6, 3e-4) if w.dtype == torch.float32 else (5e-10, 5e-10)

def interval(value):
    size = 1 + sum((n - 1) * stride for n, stride in zip(value.shape, value.stride()))
    return value.data_ptr(), value.data_ptr() + size * value.element_size()

for case in data['cases']:
    args = case['features'], parameter.detach(), case['source'], case['target']
    saved_inputs = tuple(value.clone() for value in args)
    actual = tuple(runner(*args))
    torch.testing.assert_close(args, saved_inputs, atol=0, rtol=0)
    torch.testing.assert_close(actual, case['expected'], atol=atol, rtol=rtol, check_dtype=False)
    intervals = [interval(value) for value in actual]
    for i, bounds in enumerate(intervals):
        for other in [interval(value) for value in args] + intervals[:i]:
            assert bounds[1] <= other[0] or other[1] <= bounds[0]
    saved_outputs = tuple(value.clone() for value in actual[:-1])
    parameter.grad = actual[-1]
    torch.nn.utils.clip_grad_norm_([parameter], 0.05, foreach=True)
    torch.testing.assert_close(actual[:-1], saved_outputs, atol=0, rtol=0)
    with torch.no_grad():
        parameter.add_(parameter.grad, alpha=-0.01)
    torch.testing.assert_close(parameter, case['updated'], atol=atol, rtol=rtol)
for nodes in (255, 1025) if data['dynamic'] else (data['rows']-1, data['rows']+1):
    bad_x = x.new_empty((x.shape[1], nodes)).T
    bad_types = data['cases'][0]['source'].new_zeros(nodes)
    try:
        runner(bad_x, parameter.detach(), bad_types, bad_types)
    except RuntimeError:
        pass
    else:
        raise AssertionError('The checked package accepted a node count outside its contract')
assert not any(name.startswith(('equivariantx', 'e3nn', 'tace')) for name in sys.modules)
del runner
print('AOTI checks complete', flush=True)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "faulthandler",
            "-u",
            "-c",
            script,
            str(package),
            str(data),
            str(aoti_threads),
        ],
        cwd=tmp_path,
        env={**os.environ, "AOTI_RUNTIME_CHECK_INPUTS": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"exit={result.returncode}\n{result.stdout}{result.stderr}"
    )


def test_sigma_reparam_mixed_derivatives(double_precision):
    from equivariantx.nn import SigmaReparam

    matrix = torch.randn(3, 4, requires_grad=True)
    reparam = SigmaReparam(matrix)
    torch.testing.assert_close(
        torch.linalg.matrix_norm(reparam(matrix), ord=2),
        torch.ones_like(reparam.gamma),
        atol=1e-8,
        rtol=1e-6,
    )
    before = {name: value.clone() for name, value in reparam.named_buffers()}

    def apply(weight, gamma):
        return torch.func.functional_call(reparam, {"gamma": gamma}, (weight,)).sin()

    assert torch.autograd.gradcheck(apply, (matrix, reparam.gamma))
    assert torch.autograd.gradgradcheck(apply, (matrix, reparam.gamma))
    for name, value in reparam.named_buffers():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("space", ["o3", "o2", "co3", "co2"])
def test_linear_partial_bias(space):
    import equivariantx as eqx

    group = getattr(eqx, space)
    vector = "1o" if space.endswith("3") else "1m"
    out = f"2x0e+{vector}+3x0e+0e"
    mask = [True, False, False, True]
    linear = group.Linear("0e", out, biases=mask, backend="torch")
    assert repr(linear).endswith(", bias=out[0, 3])")
    with torch.no_grad():
        linear.bias.fill_(1)
    y = linear(torch.zeros(2, 1))
    expected = torch.zeros_like(y)
    expected[:, :2] = 1
    expected[:, -1] = 1
    torch.testing.assert_close(y, expected)
    y.sum().backward()
    torch.testing.assert_close(linear.bias.grad, torch.full((3,), 2.0))
    with pytest.raises(ValueError):
        group.Linear("0e", out, biases=[False, True, False, False])


@pytest.mark.parametrize("space", ["o3", "o2", "co3", "co2"])
@pytest.mark.parametrize("weight_layout", ["list", "flat"])
def test_linear_weight_storage(space, weight_layout, double_precision):
    import equivariantx as eqx
    from equivariantx.nn.linear import weight_matrices

    group = getattr(eqx, space)
    a, b = (
        ("2x0e+3x1o", "4x0e+2x1o")
        if space.endswith("3")
        else ("2x0e+3x1m", "4x0e+2x1m")
    )
    linear = group.Linear(
        a, b, weight_layout=weight_layout, biases=True, backend="torch"
    )
    assert (
        repr(linear) == f"Linear({linear.irreps_in} -> {linear.irreps_out}, bias=True)"
    )
    assert isinstance(
        linear.weight,
        torch.nn.ParameterList if weight_layout == "list" else torch.nn.Parameter,
    )
    x = torch.randn(3, linear.irreps_in.dim, requires_grad=True)
    w = linear.get_weights()
    matrix = weight_matrices(w, linear.weight_shapes)
    for index, value in enumerate(linear.weight_views()):
        torch.testing.assert_close(value, matrix[index], atol=0, rtol=0)
        if weight_layout == "list":
            assert value is linear.weight[index]
    for weight in (w, matrix):
        torch.testing.assert_close(linear(x, weight), linear(x), atol=0, rtol=0)
    actual = torch.compile(linear, backend="aot_eager", fullgraph=True)(x)
    expected = linear(x)
    torch.testing.assert_close(actual, expected)
    for left, right in zip(
        torch.autograd.grad(actual.sin().sum(), (x, *linear.parameters())),
        torch.autograd.grad(expected.sin().sum(), (x, *linear.parameters())),
    ):
        torch.testing.assert_close(left, right)
    ext = group.Linear(
        a, b, internal_weights=False, shared_weights=False, backend="torch"
    )
    assert repr(ext) == f"Linear({ext.irreps_in} -> {ext.irreps_out}, bias=False)"
    external = [v.detach().expand(3, *v.shape).clone().requires_grad_() for v in matrix]
    flat = torch.cat([v.flatten(-2) for v in external], dim=-1)
    actual, expected = ext(x, external), ext(x, flat)
    for _ in range(3):
        torch.testing.assert_close(actual, expected)
        gradients = [
            torch.autograd.grad(y.sin().sum(), (x, *external), create_graph=True)
            for y in (actual, expected)
        ]
        for left, right in zip(*gradients):
            torch.testing.assert_close(left, right)
        actual, expected = [
            torch.cat([g.flatten() for g in values]) for values in gradients
        ]
    indexed = group.ElementLinear(ext, element_mode="single", backend="torch")
    types = torch.tensor([2, 0, 1])
    torch.testing.assert_close(indexed(x, external, types), indexed(x, flat, types))


@pytest.mark.parametrize("space", ["o3", "o2", "co3", "co2"])
def test_irrep_sigma_reparam(space, double_precision):
    import equivariantx as eqx
    from equivariantx.nn import IrrepSigmaReparam

    group = getattr(eqx, space)
    linear = group.Linear("2x0e+3x0e", "3x0e+2x0e", biases=True)
    weights = tuple(linear.weight)
    layer = IrrepSigmaReparam(linear, weights)
    assert len(layer.blocks) == 1
    matrix = layer.matrices(layer(weights))[0]
    torch.testing.assert_close(
        torch.linalg.matrix_norm(matrix, ord=2), torch.ones(()), atol=1e-6, rtol=1e-6
    )
    output = linear(torch.randn(3, 5), layer(weights))
    derivative = torch.autograd.grad(
        output.sin().sum(), (*weights, *layer.parameters()), create_graph=True
    )
    loss = sum(value.square().sum() for value in derivative)
    for value in torch.autograd.grad(loss, (*weights, *layer.parameters())):
        assert value.isfinite().all()
