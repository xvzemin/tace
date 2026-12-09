"""Structural product conversion and mixed-gradient parity for unnamed models."""

import pytest
import torch

pytest.importorskip("tace.models.spherical.prod")
from e3nn import o3

from atomfuse.models.tace.common import shared_parameter_copy
from atomfuse.models.tace.products import product_rule
from tace.models.spherical.prod import (
    FullyConnectedAsymmetricContraction,
    FullyConnectedSymmetricContraction,
    SymmetricContraction,
)


def make_product(kind, degree=2, agnostic=False, channels=3):
    return kind(
        layer=0,
        num_layers=2,
        num_elements=3,
        Lmax=1,
        lmax=1,
        num_channel=channels,
        target_irreps=o3.Irreps("0e+1o"),
        irreps_in=o3.Irreps(f"{channels}x0e+{channels}x1o"),
        correlation=[degree, degree],
        l1l2=None,
        bias=True,
        nonlinear=None,
        parity=True,
        agnostic=agnostic,
    )


@pytest.mark.parametrize(
    "kind,degree,agnostic",
    [
        (FullyConnectedSymmetricContraction, 2, False),
        (FullyConnectedSymmetricContraction, 3, True),
        (FullyConnectedAsymmetricContraction, 3, False),
    ],
)
@pytest.mark.parametrize(
    "backend,device", [("torch", "cpu"), ("torch", "cuda"), ("cuda", "cuda")]
)
@pytest.mark.parametrize("merge_type", [None, "scaled_add", "layerscale", "rezero"])
def test_local_product_execution(
    monkeypatch, double_precision, kind, degree, agnostic, backend, device, merge_type
):
    from tace.models.merge import get_merge_layer

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setenv("TACE_USE_EQX", "0")
    source = make_product(kind, degree, agnostic).to(device)
    source.merge = get_merge_layer(merge_type, source.irreps_out, 4).to(device)
    with torch.no_grad():
        for name, p in source.named_parameters():
            if name.endswith("bias"):
                p.normal_(std=0.2)
    lower, _ = product_rule(source, backend=backend, task="training")
    candidate = lower(shared_parameter_copy(source))
    assert candidate.state_dict().keys() == source.state_dict().keys()
    before = dict(source.named_parameters())
    after = dict(candidate.named_parameters())
    assert before.keys() == after.keys() and all(
        p is after[n] for n, p in before.items()
    )
    candidate.load_state_dict(source.state_dict(), strict=True)
    assert type(source) is kind
    assert not hasattr(source, "scheduled_contraction")
    x = torch.randn(7, source.irreps_in.dim, device=device, requires_grad=True)
    types = torch.tensor([0, 1, 2, 0, 1, 2, 1], device=device)
    batch = torch.zeros_like(types)
    residual = torch.randn(7, source.irreps_out.dim, device=device)

    def evaluate(layer):
        pred = layer(x, types, residual, batch)
        (deriv,) = torch.autograd.grad(pred.square().sum(), x, create_graph=True)
        mixed = torch.autograd.grad(
            deriv.square().sum(), (x, *before.values()), allow_unused=True
        )
        return pred, deriv, *mixed

    actual, expected = evaluate(candidate), evaluate(source)
    for a, b in zip(actual, expected, strict=True):
        if a is None or b is None:
            assert a is b
        else:
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)


def test_unsupported_products_are_left_native(monkeypatch):
    monkeypatch.setenv("TACE_USE_EQX", "0")

    class DifferentForward(FullyConnectedSymmetricContraction):
        pass

    hooked = make_product(FullyConnectedSymmetricContraction)
    hooked.coefs[0].register_forward_hook(lambda module, inputs, output: output * 2)
    for module in (
        make_product(DifferentForward),
        make_product(FullyConnectedSymmetricContraction, degree=1),
        hooked,
    ):
        assert product_rule(module, backend="torch", task="inference")[0] is None


def make_bilinear(grouped, agnostic, *, elements=4, cartesian=False):
    from tace.models.spherical.tece_oam_rra import BilinearACE, BilinearMoEACE

    product_cls = BilinearMoEACE if grouped else BilinearACE
    layer = product_cls(
        layer=0,
        num_layers=2,
        num_elements=elements,
        Lmax=2 if cartesian else 1,
        lmax=2 if cartesian else 1,
        num_channel=4,
        target_irreps=o3.Irreps("0e+1o+2e" if cartesian else "0e+1o"),
        irreps_in=o3.Irreps("4x0e+4x1o+4x2e" if cartesian else "4x0e+4x1o"),
        correlation=[2, 2],
        l1l2=None,
        bias=True,
        nonlinear="bilinear_gate",
        parity=True,
        agnostic=agnostic,
    )
    if cartesian:
        from tace.models.cartesian.layers import cartesian_modules

        return cartesian_modules(layer)
    return layer


@pytest.mark.parametrize("existing", [False, True])
def test_bilinear_host_selection(monkeypatch, existing):
    from atomfuse.models.tace.products import host_product_provider

    monkeypatch.setenv("TACE_USE_EQX", str(int(existing)))
    p = make_bilinear(True, False)
    assert not hasattr(p, "eqx_ace")
    assert host_product_provider(p) is None
    assert product_rule(p, backend="cuda", task="training")[0] is None
    if torch.cuda.is_available():
        p.cuda()
        assert host_product_provider(p) is None
        assert product_rule(p, backend="torch", task="training")[0] is None
        assert (
            product_rule(p, backend="cuda", task="training", automatic=True)[0]
            is not None
        ) == existing
        assert product_rule(p, backend="cuda", task="training")[0] is not None
        if not existing:
            with monkeypatch.context() as m:
                m.setattr(p, "_merge_shared_expert", lambda a, b: a - b)
                assert product_rule(p, backend="cuda", task="training")[0] is None
            with monkeypatch.context() as m:
                m.setattr(p.coefs[1], "torch_linear", torch.nn.Identity())
                assert product_rule(p, backend="cuda", task="training")[0] is None
            with monkeypatch.context() as m:
                m.setattr(p.shared_coefs[1], "use_lora", True, raising=False)
                m.setattr(p.shared_coefs[1], "lora_A", object(), raising=False)
                assert product_rule(p, backend="cuda", task="training")[0] is None
        p.aces[0].register_forward_hook(lambda module, args, output: 2 * output)
        assert product_rule(p, backend="cuda", task="training")[0] is None


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="native CUDA bilinear contraction"
)
@pytest.mark.parametrize(
    "grouped,agnostic,elements,cartesian",
    [
        (False, True, 4, False),
        (False, False, 4, False),
        (True, False, 4, False),
        (True, False, 32, False),
        (False, True, 4, True),
        (True, False, 32, True),
    ],
)
def test_bilinear_live_second_order(
    monkeypatch,
    double_precision,
    grouped,
    agnostic,
    elements,
    cartesian,
):
    monkeypatch.setenv("TACE_USE_EQX", "0")
    p = make_bilinear(grouped, agnostic, elements=elements, cartesian=cartesian).cuda()
    with torch.no_grad():
        for n, v in p.named_parameters():
            if n.endswith("bias"):
                v.normal_(std=0.1)
    lower, _ = product_rule(p, backend="cuda", task="training")
    q = lower(shared_parameter_copy(p))
    assert list(q.state_dict()) == list(p.state_dict())
    q.load_state_dict(p.state_dict(), strict=True)
    params = tuple(p.parameters())
    assert all(a is b for a, b in zip(params, q.parameters(), strict=True))
    assert not tuple(q.scheduled_contraction.parameters())
    assert not q.scheduled_contraction.state_dict()
    assert not hasattr(p, "scheduled_contraction")

    def coordinates(irreps):
        if cartesian:
            from equivariantx import co3

            basis = co3.ChangeOfBasis(irreps, backend="torch").cuda()
            return basis.irreps_in.randn(
                6, -1, device="cuda", requires_grad=True
            ), basis
        return irreps.randn(
            6, -1, device="cuda", requires_grad=True
        ), torch.nn.Identity()

    x, input_basis = coordinates(p.irreps_in)
    sc, residual_basis = coordinates(p.irreps_out)
    direction = torch.randn_like(x)
    types = torch.tensor([3, 1, 0, 1, 2, 3], device="cuda")
    calls = []
    q.scheduled_contraction.register_forward_hook(
        lambda m, a, out: calls.append((a[3].shape[0], a[4].clone()))
    )

    def forward(layer):
        return layer(input_basis(x), types, residual_basis(sc), torch.zeros_like(types))

    def run(layer):
        y = forward(layer)
        energy = y.square().mean()
        (force,) = torch.autograd.grad(energy, x, create_graph=True)
        grads = torch.autograd.grad(
            energy + (force * direction).sum(), (x, sc, *params)
        )
        return y.detach(), force.detach(), grads

    history = []
    for step in range(2):
        a, da, ga = run(p)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            b, db, gb = run(q)
        assert len(calls) == step + 1
        rows, routing = calls[-1]
        compact = elements >= 4 * types.numel()
        assert rows == (types.numel() if compact else 1 if agnostic else elements)
        expected_types = (
            torch.arange(types.numel(), device=types.device)
            if compact
            else torch.zeros_like(types)
            if agnostic
            else types
        )
        torch.testing.assert_close(routing, expected_types)
        assert any(
            e.key == "eqx_tace_product::bilinear_ace" for e in prof.key_averages()
        )
        for expected, actual in zip((a, da, *ga), (b, db, *gb), strict=True):
            torch.testing.assert_close(expected, actual, atol=5e-11, rtol=5e-10)
        history.append(b)
        if step == 0:
            with torch.no_grad():
                for param, grad in zip(params, gb[2:], strict=True):
                    param.add_(grad, alpha=-0.02)
            types = types.roll(1)
    assert not torch.allclose(*history)
    if compact:
        q.eval()
        with torch.no_grad():
            torch.testing.assert_close(forward(q), forward(p))
        rows, routing = calls[-1]
        assert rows == elements  # Inference already needs no species-table adjoints.
        torch.testing.assert_close(routing, types)


def test_existing_eqx_schedule_is_preserved(monkeypatch):
    from atomfuse.models.tace.products import host_product_provider

    monkeypatch.delenv("TACE_USE_EQX", raising=False)
    source = make_product(FullyConnectedSymmetricContraction).float()
    lower, reason = product_rule(source, backend="cuda", task="inference")
    assert lower is None and "existing" in reason
    assert host_product_provider(source) == "eqx_torch"
    if torch.cuda.is_available():
        assert host_product_provider(source.cuda()) == "eqx_cuda"


def test_nonlinear_torch_is_opt_in(monkeypatch):
    monkeypatch.setenv("TACE_USE_EQX", "0")
    source = make_product(FullyConnectedAsymmetricContraction)
    assert (
        product_rule(source, backend="torch", task="training", automatic=True)[0]
        is None
    )
    assert (
        product_rule(source, backend="torch", task="training", automatic=False)[0]
        is not None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_existing_cuda_nonlinear_schedule_is_preserved(monkeypatch):
    monkeypatch.setenv("TACE_USE_EQX", "1")
    source = make_product(FullyConnectedAsymmetricContraction).float().cuda()
    for backend in ("torch", "cuda"):
        lower, reason = product_rule(source, backend=backend, task="training")
        assert lower is None and "existing" in reason


@pytest.mark.parametrize("host,other", [("torch", "cuda"), ("cuda", "torch")])
def test_mace_selects_existing_program_without_rebuilding(monkeypatch, host, other):
    monkeypatch.setattr("equivariantx.ops.config.DEFAULT_BACKEND", host)
    monkeypatch.setenv("TACE_USE_EQX", "1")
    monkeypatch.setenv("TACE_USE_CUE", "0")
    source = make_product(SymmetricContraction, degree=3)
    native, reason = product_rule(source, backend=host, task="inference")
    assert native is None and "already" in reason
    lower, _ = product_rule(source, backend=other, task="training")
    clone = shared_parameter_copy(source)
    program = clone.product
    candidate = lower(clone)
    assert candidate.product is program and candidate.product.backend == other
    assert source.product.backend == host and candidate.weight is source.weight
    assert candidate.state_dict().keys() == source.state_dict().keys()
    assert candidate.product.metadata == source.product.metadata
    candidate.product.register_forward_hook(lambda module, args, output: output * 2)
    assert product_rule(candidate, backend=host, task="inference")[0] is None


def test_existing_mace_cue_provider_is_preserved(monkeypatch):
    pytest.importorskip("cuequivariance_torch")
    monkeypatch.setenv("TACE_USE_EQX", "0")
    monkeypatch.setenv("TACE_USE_CUE", "1")
    source = make_product(SymmetricContraction)
    assert source.product.use_cue and source.product.fused_tp is not None
    for backend in ("torch", "cuda"):
        lower, reason = product_rule(source, backend=backend, task="training")
        assert lower is None and "CuEq" in reason


@pytest.mark.parametrize(
    "host,device,backend,provider",
    [
        ("torch", "cpu", "torch", "eqx_torch"),
        ("cueq", "cpu", "torch", "eqx_torch"),
        ("eqx", "cuda", "cuda", "eqx_cuda"),
        ("cueq", "cuda", "torch", "cueq"),
    ],
)
def test_plan_identifies_host_mace_provider(
    monkeypatch, host, device, backend, provider
):
    from unittest.mock import patch

    from atomfuse.models.tace.planner import plan
    from atomfuse.tests.test_tace_plan import make_model
    from equivariantx.ops.cuda.o3 import symmetric_contraction as cuda_kernel
    from equivariantx.ops.torch.o3 import symmetric_contraction as torch_kernel
    from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
    from tace.utils.env import ACCELERATION_ENV

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if host == "cueq":
        pytest.importorskip("cuequivariance_torch")
    for variable in ACCELERATION_ENV.values():
        monkeypatch.setenv(variable, "0")
    monkeypatch.setenv("TACE_USE_EQX", "1" if host == "eqx" else "0")
    monkeypatch.setenv("TACE_USE_CUE", "1" if host == "cueq" else "0")
    monkeypatch.setitem(DEFAULT_MODEL_CONFIG["product_basis"], "type", "mace")
    source = make_model().eval().to(device)
    report = plan(source, backend=backend)
    regions = [
        r
        for r in report.regions
        if r.path.startswith("products.") and r.path.count(".") == 1
    ]
    assert regions and all(
        (r.implementation, r.provenance, r.provider)
        == ("native", "host_selected", provider)
        for r in regions
    )
    layer = source.readout_fn.representation.products[0]
    op = layer.product
    if provider == "cueq":
        target, member = op.fused_tp, "forward"
    else:
        target, member = (
            (cuda_kernel if provider == "eqx_cuda" else torch_kernel),
            "uuu",
        )
    with patch.object(target, member, wraps=getattr(target, member)) as hit:
        x = layer.weight.new_zeros(3, layer.irreps_in.dim)
        types = torch.tensor([0, 1, 0], device=device)
        layer(x, types, None, torch.zeros_like(types))
        hit.assert_called_once()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_mace_plan_retarget_efs_and_live_sgd(monkeypatch, double_precision):
    from atomfuse import optimize
    from atomfuse.tests.test_tace_plan import (
        EFS,
        efs_loss,
        graph,
        make_model,
    )
    from equivariantx.ops.cuda.o3 import symmetric_contraction as cuda_kernel
    from equivariantx.ops.torch.o3 import symmetric_contraction as torch_kernel
    from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
    from tace.utils.env import ACCELERATION_ENV

    for variable in ACCELERATION_ENV.values():
        monkeypatch.setenv(variable, "0")
    monkeypatch.setitem(DEFAULT_MODEL_CONFIG["product_basis"], "type", "mace")
    source, reference = (make_model().cuda().train() for _ in range(2))
    reference.load_state_dict(source.state_dict())
    params = dict(source.named_parameters())
    # The optimizer predates all of the retargetings.
    optimizer = torch.optim.SGD(source.parameters(), lr=0.005)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.005)
    data = graph("cuda")
    expected = reference(data)
    active = source
    called = []
    for kernel, name in ((torch_kernel, "torch"), (cuda_kernel, "cuda")):

        def observe(*args, name=name, forward=kernel.uuu):
            called.append(name)
            return forward(*args)

        monkeypatch.setattr(kernel, "uuu", observe)
    for backend in ("cuda", "torch", "cuda"):
        active = optimize(active, family="tace", task="training", backend=backend)
        assert (
            optimize(active, family="tace", task="training", backend=backend) is active
        )
        assert active.state_dict().keys() == source.state_dict().keys()
        assert all(param is params[key] for key, param in active.named_parameters())
        assert all(
            p.product.backend == "torch"
            for p in source.readout_fn.representation.products
        )
        called.clear()
        got = active(data)
        assert called == [backend] * len(active.readout_fn.representation.products)
        for key in EFS:
            torch.testing.assert_close(got[key], expected[key], rtol=1e-7, atol=1e-9)
    efs_loss(expected).backward()
    efs_loss(got).backward()
    ref_params = dict(reference.named_parameters())
    assert active.readout_fn.representation.products[0].weight.grad.abs().max() > 0
    for name, param in params.items():
        torch.testing.assert_close(
            param.grad, ref_params[name].grad, rtol=2e-7, atol=1e-9
        )
    optimizer.step()
    ref_optimizer.step()
    for name, param in params.items():
        torch.testing.assert_close(param, ref_params[name], rtol=2e-7, atol=1e-9)
    updated, ref_updated = active(data), reference(data)
    assert not torch.equal(updated["energy"], got["energy"])
    for key in EFS:
        torch.testing.assert_close(updated[key], ref_updated[key], rtol=2e-7, atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph training")
@pytest.mark.parametrize(
    "kind,merge_type",
    [
        ("mace", None),
        ("nl_cgtp", None),
        ("bilinear", None),
        ("nl_cgtp", "layerscale"),
        ("bilinear", "rezero"),
    ],
)
def test_spherical_product_training_bucket(kind, merge_type, monkeypatch):
    from atomfuse import optimize
    from atomfuse.models.tace import products, training
    from atomfuse.models.tace.replay_loss import _validate_model
    from atomfuse.ops.cuda import bilinear
    from atomfuse.tests.test_regional_aoti import _cases
    from atomfuse.tests.test_tace_plan import EFS, make_model
    from equivariantx.ops.cuda.o3 import symmetric_contraction
    from tace.models.spherical.tace import SphericalTACE
    from tace.utils.env import ACCELERATION_ENV

    for flag in ACCELERATION_ENV.values():
        monkeypatch.setenv(flag, "0")
    torch.set_default_dtype(torch.float32)

    def build(**cfg):
        if merge_type is not None:
            cfg["resnet"].update(
                merge_type=merge_type, type="BAB", use_first_resnet=True
            )
        if kind == "bilinear":
            cfg["num_channel"] = 4
            cfg["product_basis"].update(
                type="cgtp", nonlinear="bilinear_gate", correlation=2
            )
        else:
            cfg["product_basis"].update(type=kind, correlation=3)
        return SphericalTACE(**cfg)

    src, ref = (make_model(build).train().cuda() for _ in range(2))
    ref.load_state_dict(src.state_dict())
    opt, ref_opt = (torch.optim.SGD(m.parameters(), lr=0.02) for m in (src, ref))
    model = optimize(src, family="tace", backend="cuda", task="training")
    rep = model.readout_fn.representation
    assert training.supports_training_buckets(model)
    assert _validate_model(model) == EFS
    assert not products.spherical_bucket_product(
        ref.readout_fn.representation.products[0]
    )
    first = rep.products[0]
    if kind == "mace":
        target, kernel = symmetric_contraction, "uuu"
        with monkeypatch.context() as mp:
            mp.setattr(first.product, "use_cue", True)
            assert not training.supports_training_buckets(model)
    elif kind == "bilinear":
        target, kernel = bilinear, "evaluate"
        with monkeypatch.context() as mp:
            mp.setattr(first.scheduled_contraction, "backend", "torch")
            assert not training.supports_training_buckets(model)
    else:
        target, kernel = products, "channel_product"
        with monkeypatch.context() as mp:
            mp.setattr(
                first, "eqx_metadata", "different whole-product fusion", raising=False
            )
            assert not training.supports_training_buckets(model)
        with monkeypatch.context() as mp:
            mp.setattr(first.aces[0], "schedule_backend", "torch")
            assert not training.supports_training_buckets(model)

    cases = _cases()
    for i, b in enumerate(cases):
        b["energy"] = b["positions"].new_tensor([0.2, -0.3]) + i * 0.1
        b["forces"] = 0.15 * b["positions"].sin()
        b["stress"] = 0.02 * b["lattice"]
    raw_pack = training._pack

    def active(data, *args, **kwargs):
        packed = raw_pack(data, *args, **kwargs)
        packed["lattice"][-1] = torch.diag(
            packed["lattice"].new_tensor([0.8, 1.1, 1.3])
        )
        packed["energy"][-1] = 110
        packed["forces"][len(data["positions"]) :] = -15
        packed["stress"][-1] = 20
        return packed

    monkeypatch.setattr(training, "_pack", active)
    called = []
    implementation = getattr(target, kernel)

    def observe(*args, **kwargs):
        called.append(True)
        return implementation(*args, **kwargs)

    monkeypatch.setattr(target, kernel, observe)
    bucket = training.BucketedEFSTrainingStep(
        model, opt, cases[0], max_atoms=6, max_edges=12
    )
    assert len(called) >= sum(
        len(p.aces) if kind == "nl_cgtp" else 1 for p in rep.products
    )
    graph = bucket.step.graph
    for step_index, data in enumerate(cases):
        ref_opt.zero_grad(set_to_none=True)
        expected = ref(dict(data))
        loss = (
            ((expected["energy"] - data["energy"]) / data["ptr"].diff()).square().mean()
        )
        for k in ("forces", "stress"):
            loss = loss + (expected[k] - data[k]).square().mean()
        loss.backward()
        ref_opt.step()
        result = bucket(data)
        assert bucket.step.graph is graph
        for k in EFS:
            torch.testing.assert_close(
                result[k], expected[k], atol=3e-5, rtol=4e-4, msg=k
            )
        torch.testing.assert_close(result["loss"], loss, atol=3e-5, rtol=4e-4)
        for (name, p), (ref_name, q) in zip(
            model.named_parameters(), ref.named_parameters(), strict=True
        ):
            assert name == ref_name and (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                torch.testing.assert_close(
                    p.grad, q.grad, atol=3e-5, rtol=4e-4, msg=name
                )
            torch.testing.assert_close(p, q, atol=2e-6, rtol=3e-5, msg=name)
        for product in rep.products:
            if kind == "mace":
                live = (product.weight,)
            elif kind == "bilinear":
                live = tuple(product.coefs[1].weight)
            else:
                live = tuple(product.linear_up.parameters())
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in live
            )
            if merge_type == "rezero" and step_index == 0:
                assert all(p.grad.count_nonzero() == 0 for p in live)
            else:
                assert any(p.grad.abs().max() > 0 for p in live)
