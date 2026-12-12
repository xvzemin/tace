"""Test rotary TECE execution, compilation and export."""

from types import SimpleNamespace

import pytest
import torch


def _rotary_model():
    from atomfuse.tests.test_tace_plan import make_model
    from tace.models.spherical.tace import SphericalTACE

    def build(**cfg):
        cfg.update(parity=False, num_channel=4, mmax=1, lmax=1, Lmax=1)
        cfg["atomic_basis"].update(type=["cgtp", "so2"], num_head=2)
        cfg["edge_update"]["type"] = "element2"
        return SphericalTACE(**cfg)

    return make_model(build)


def test_rotary_rules_preserve_host_and_unsupported_activations(monkeypatch):
    from atomfuse.models.tace.tece_oam_rra.regional import rotary_rule

    monkeypatch.setenv("TACE_USE_EQX", "0")
    monkeypatch.setenv("TACE_MEMORY_FIRST", "1")
    block = _rotary_model().readout_fn.representation.interactions[1]

    def reason():
        lower, detail = rotary_rule(block, backend="cuda", task="training")
        assert lower is None
        return detail

    assert "FP32 or FP64" in reason()
    assert block.rejector._eqx_metadata is None
    with monkeypatch.context() as mp:
        mp.delenv("TACE_MEMORY_FIRST")
        assert "speed-first" in reason()
        mp.setenv("TACE_MEMORY_FIRST", "0")
        assert "speed-first" in reason()
    with block.edge_info.register_forward_hook(lambda *args: None):
        assert "customized" in reason()
    with monkeypatch.context() as mp:
        # A name match is insufficient to inline an unknown activation.
        mp.setattr(block.rejector, "scalar_act", type("SiLU", (torch.nn.ReLU,), {})())
        assert "unsupported" in reason()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="regional rotary CUDA stream")
def test_regional_rotary_preserves_frames_and_force_training(
    monkeypatch, double_precision
):
    from atomfuse import optimize
    from atomfuse.models.tace.tece_oam_rra.regional import (
        StreamedRotaryInteraction,
    )
    from atomfuse.tests.test_tace_plan import EFS, efs_loss, graph

    monkeypatch.setenv("TACE_USE_EQX", "0")
    monkeypatch.setenv("TACE_MEMORY_FIRST", "1")
    host = _rotary_model().cuda().double().train()
    original = host.readout_fn.representation.interactions[1].rejector
    original.prepare_eqx()
    original.scalar_act = torch.nn.Tanh()
    fast = optimize(host, family="tace", backend="cuda", regional_only=True)
    rep = fast.readout_fn.representation
    assert type(rep.interactions[1]) is StreamedRotaryInteraction
    assert (
        not rep.use_packed_wigner
        and not host.readout_fn.representation.use_packed_wigner
    )
    assert tuple(fast.state_dict()) == tuple(host.state_dict())
    assert optimize(fast, family="tace", backend="cuda", regional_only=True) is fast
    edge_index = graph("cuda")["edge_index"]
    features = torch.ones(1, device="cuda")
    route = rep.interactions[1]._rotary_radial
    parts = ((features, None), (features, edge_index[1]), (features, edge_index[0]))
    assert route(features, parts, edge_index) is not None
    assert route(features, (parts[0], parts[2], parts[1]), edge_index) is None
    assert route(features, (*parts, parts[-1]), edge_index) is None

    def eval_step(model):
        out = model(graph("cuda"))
        grads = torch.autograd.grad(
            efs_loss(out), tuple(host.parameters()), allow_unused=True
        )
        return tuple(out[k] for k in EFS), grads

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        actual = eval_step(fast)
    calls = {e.key: e.count for e in prof.key_averages()}
    assert calls["atomfuse::tece_interaction"] == 1
    assert calls["atomfuse::tece_contraction"] > 0
    torch.testing.assert_close(actual, eval_step(host), rtol=1e-7, atol=5e-8)
    restored = optimize(fast, family="tace", backend="torch", regional_only=True)
    assert type(restored.readout_fn.representation.interactions[1]) is type(
        host.readout_fn.representation.interactions[1]
    )


@pytest.mark.parametrize(
    "device,provider",
    [("cpu", "native"), ("cuda", "native"), ("cuda", "eqx"), ("cuda", "regional")],
)
def test_rotary_owned_receiver_messages(
    monkeypatch, double_precision, device, provider
):
    """Ghosts supply keys/values; softmax and scatter normalize only owner queries."""
    from types import SimpleNamespace

    from atomfuse.models.tace.common import shared_parameter_copy
    from atomfuse.models.tace.tece_oam_rra.regional import rotary_rule

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setenv("TACE_USE_EQX", "0")
    monkeypatch.setenv("TACE_MEMORY_FIRST", "1")
    rep = _rotary_model().double().to(device).readout_fn.representation
    layer = rep.interactions[1]
    n, owners = 6, 3
    idx = torch.tensor([[5, 3, 4, 5, 1, 0, 3], [1, 1, 0, 1, 0, 1, 0]], device=device)
    c = rep.edge_updates[1].source_embedding.embedding_dim

    def rand(*dims):
        return torch.randn(
            *dims, dtype=torch.float64, device=device, requires_grad=True
        )

    x, src, dst = rand(n, layer.irreps_in.dim), rand(n, c), rand(n, c)
    e = idx.shape[1]
    edge = rand(e, layer.edge_info.mlp[0].in_dim - 2 * c)
    vec, basis, cutoff = rand(e, 3), rand(e, layer.num_radial_basis), rand(e, 1)
    hidden = ((edge, None), (dst, idx[1]), (src, idx[0]))
    inp = (
        x,
        vec,
        basis,
        cutoff,
        edge,
        src,
        dst,
        *layer.edge_info.parameters(),
        *layer.rejector.parameters(),
    )
    w, wi = rep.o2_angular_basis(vec)

    def run(block, count):
        graph = SimpleNamespace(
            lmp_natoms=(owners, n - owners),
            lmp_data=object() if count is not None else None,
        )
        y = block._compute_messages(
            x,
            None,
            basis,
            hidden,
            None,
            idx,
            cutoff.sigmoid(),
            w.contiguous(),
            wi.contiguous(),
            graph=graph,
        )
        assert y.shape[0] == (owners if count is not None else n)
        assert y.untyped_storage().nbytes() == y.numel() * y.element_size()
        y = y[:owners]
        assert torch.count_nonzero(y[2]) == 0
        first = torch.autograd.grad(
            y.sin().sum(), inp, create_graph=True, retain_graph=True, allow_unused=True
        )
        assert first[0][5].abs().sum() > 0
        second = torch.autograd.grad(
            first[1].square().sum(), inp, retain_graph=True, allow_unused=True
        )
        return y, first, second

    oracle = run(layer, None)
    if provider == "regional":
        lower, why = rotary_rule(layer, backend="cuda", task="inference")
        assert lower is not None, why
        layer = lower(shared_parameter_copy(layer))
    elif provider == "eqx":
        monkeypatch.setenv("TACE_USE_EQX", "1")
        assert layer.use_eqx
    torch.testing.assert_close(run(layer, owners), oracle, atol=2e-8, rtol=2e-8)
    empty = idx[:, :0]
    for count in (0, owners):
        graph = SimpleNamespace(lmp_natoms=(count, n - count), lmp_data=object())
        # Dense radial inputs also admit empty graphs; they need no dummy edge.
        output = layer._compute_messages(
            x,
            None,
            basis[:0],
            rand(0, layer.edge_info.mlp[0].in_dim),
            None,
            empty,
            cutoff[:0],
            w[:0],
            wi[:0],
            graph=graph,
        )
        assert output.shape == (count, oracle[0].shape[1])
        assert output.count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rotary row maps")
def test_exported_rotary_arbitrary_rows(monkeypatch, double_precision):
    """Changing a feature-table row must not change the physical endpoints."""
    from atomfuse import optimize

    monkeypatch.setenv("TACE_USE_EQX", "0")
    monkeypatch.setenv("TACE_MEMORY_FIRST", "1")
    native = _rotary_model().cuda().train()
    optimized = optimize(
        native, family="tace", backend="cuda", task="training", regional_only=True
    )
    rep = native.readout_fn.representation

    class Messages(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x, edge, a, b, index, rows_a, rows_b, basis, cutoff, w, winv):
            return self.layer._compute_messages(
                x,
                None,
                basis,
                ((edge, None), (a, rows_a), (b, rows_b)),
                None,
                index,
                cutoff,
                w,
                winv,
            )

    layer = rep.interactions[1]
    eager = Messages(layer)
    streamed = Messages(optimized.readout_fn.representation.interactions[1])

    def sample(e):
        n, c = 5, rep.edge_updates[1].source_embedding.embedding_dim

        def rand(*s):
            return torch.randn(s, device="cuda")

        index = torch.randint(n, (2, e), device="cuda")
        w, winv = rep.o2_angular_basis(rand(e, 3))
        return (
            rand(n, layer.irreps_in.dim),
            rand(e, layer.edge_info.mlp[0].in_dim - 2 * c),
            rand(7, c),
            rand(8, c),
            index,
            index[1],
            index[0],
            rand(e, layer.num_radial_basis),
            rand(e, 1).sigmoid(),
            w.contiguous(),
            winv.contiguous(),
        )

    edges = torch.export.Dim("edges", min=2, max=32)
    dims = tuple(
        ({0: edges} if i in (1, 5, 6, 7, 8, 9, 10) else {1: edges} if i == 4 else {})
        for i in range(11)
    )
    ep = torch.export.export(streamed, sample(7), dynamic_shapes=dims, strict=True)
    calls = [n for n in ep.graph.nodes if n.op == "call_function"]
    from equivariantx.utils.metadata import parse_metadata

    (stream,) = [
        n for n in calls if n.target == torch.ops.atomfuse.tece_interaction.default
    ]
    _, base = parse_metadata(stream.args[0])
    tables = [
        (stream.args[-1][slot], stream.args[-1][kind[1]])
        for op, _, _, data in base[0]
        if op == "input"
        for slot, kind in [data]
        if isinstance(kind, tuple) and kind[0] == "indexed"
    ]
    assert [(v.name, rows.name) for v, rows in tables] == [
        ("a", "rows_a"),
        ("b", "rows_b"),
    ]
    # Each row input goes directly to the streamed operation. The remaining
    # index_selects permute angular columns and must not be mistaken for row gathers.
    assert all(set(rows.users) == {stream} for _, rows in tables)

    for e in (7, 11):
        args = list(sample(e))
        # Independently changed maps use duplicate rows beyond the physical
        # node range, proving that the recorded endpoint views were not frozen.
        args[5] = torch.arange(e, device="cuda") % 2 + 5
        args[6] = (torch.arange(e, device="cuda") % 3 + 5).flip(0)
        args = [v.detach().requires_grad_(v.is_floating_point()) for v in args]
        checked = [v for v in args if v.requires_grad] + list(
            layer.edge_info.parameters()
        )

        def terms(m):
            out = m(*args)
            dx = torch.autograd.grad(out.square().mean(), args[0], create_graph=True)[0]
            grads = torch.autograd.grad(
                dx.square().sum() + out.square().mean(), checked
            )
            return tuple(v.detach() for v in (out, dx, *grads))

        expected = terms(eager)
        for route in (streamed, ep.module()):
            torch.testing.assert_close(terms(route), expected, atol=1.0e-8, rtol=2.0e-7)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("edges,owners", [(0, None), (9, None), (0, 4), (9, 4), (0, 0)])
def test_rotary_interaction_providers(
    edges, indexed, owners, double_precision, monkeypatch
):
    from atomfuse.models.tace.tece_oam_rra.expressions import (
        first_adjoint,
    )
    from atomfuse.ops import tece
    from equivariantx.ops import config, get_kernel
    from equivariantx.utils.program import Program

    device = "cuda" if torch.cuda.is_available() else "cpu"
    p = Program()
    specs = (
        (4, "source"),
        (2, "edge"),
        (4, "shared"),
        (4, "shared"),
        (1, "edge"),
        (1, "edge"),
        (1, "edge"),
    )
    x, score, scale, *_ = [
        p.input(i, kind, width) for i, (width, kind) in enumerate(specs)
    ]
    if indexed:
        # The row map is an operand, not an expression leaf. Its table need
        # not have one row per node, and repeated rows must accumulate gradients.
        kind = ("indexed", 8, 7)
        score = p.binary("add", score, p.input(7, kind, 2))
        specs += ((2, kind), (1, "row_map"))
    receiver = 0 if owners is None else len(specs)
    if owners is not None:
        specs += ((4, "target"),)
    v = p.binary("add", p.binary("mul", x, scale), p.input(receiver, "target", 4))
    base = (tuple(p.nodes), score, v, specs, 2, 4, 1e-6)
    description = (repr((0, 0, 4, 2)), base)
    meta = repr(description if owners is None else (*description, receiver))
    inputs = [
        torch.randn(*shape, device=device, dtype=torch.float64).requires_grad_()
        for shape in (
            (5, 1, 4),
            (edges, 2),
            (2, 2),
            (4,),
            (edges, 1),
            (edges, 1),
            (edges, 1),
        )
    ]
    inputs[4] = inputs[4].sigmoid()
    src = torch.arange(edges, device=device) % 5
    dst = (src + 1) % 3  # receiver 3 is isolated; sender 4 is a ghost
    if indexed:
        inputs.extend([torch.randn(3, 2, device=device, requires_grad=True), src % 3])
    if owners is not None:
        inputs.append(inputs[0].narrow(0, 0, owners))
    results = []
    for ordinary in (True, False):
        with monkeypatch.context() as switch:
            switch.setattr(config, "TORCH_REFERENCE", ordinary)
            results.append(
                get_kernel("tece_interaction", "torch")(meta, src, dst, inputs)
            )
    if device == "cuda":
        results.append(tece.interaction(meta, src, dst, inputs))
    for message, denominator, maximum in results:
        count = 5 if owners is None else owners
        assert message.shape == (count, 1, 4)
        assert denominator.shape == maximum.shape == (count, 2)
        if owners is not None and edges:
            (dx,) = torch.autograd.grad(
                message.square().sum(), inputs[0], retain_graph=True
            )
            assert dx[4].abs().sum() > 0 and message[3].count_nonzero() == 0
    selected = (0, 1, 2, 4, 7) if indexed else (0, 1, 2, 4)
    for result in results[1:]:
        for a, b in zip(result, results[0]):
            torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)
        if edges:
            actual, expected = [
                v[0].sin().sum() + v[1].square().sum() for v in (result, results[0])
            ]
            for _ in range(3):
                actual, expected = [
                    torch.cat(
                        [
                            g.flatten()
                            for g in torch.autograd.grad(
                                v.sin().sum(),
                                [inputs[i] for i in selected],
                                create_graph=True,
                                retain_graph=True,
                            )
                        ]
                    )
                    for v in (actual, expected)
                ]
                torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    expanded = [
        *inputs,
        *results[0],
        torch.randn_like(results[0][0]),
        torch.randn_like(results[0][1]),
    ]
    adjoint = first_adjoint(base, selected)
    contractions = []
    for ordinary in (True, False):
        with monkeypatch.context() as switch:
            switch.setattr(config, "TORCH_REFERENCE", ordinary)
            contractions.append(
                get_kernel("tece_contraction", "torch")(adjoint, src, dst, expanded)
            )
    if device == "cuda":
        contractions.append(tece.contraction(adjoint, src, dst, expanded))
    for result in contractions[1:]:
        torch.testing.assert_close(result, contractions[0], rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rotary AOTInductor")
def test_rotary_owned_dynamic_joint_aoti(tmp_path, double_precision, monkeypatch):
    """One compiled attention/force joint for independent source, owner and edge axes."""
    from torch.fx.experimental.dynamic_spec import (
        ParamsSpec,
        ShapesSpec,
        ShapeVar,
        TensorSpec,
    )
    from torch.fx.experimental.proxy_tensor import make_fx

    from atomfuse.models.tace.tece_oam_rra.interaction import stream
    from equivariantx.ops.compiler import compile_and_package

    monkeypatch.setenv("TACE_USE_EQX", "0")
    rep = _rotary_model().cuda().eval().readout_fn.representation
    layer = rep.interactions[1]
    c = layer.rejector
    c.prepare_eqx()
    assert c._eqx_metadata is not None
    hidden = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.SiLU()).cuda()
    projection = torch.randn(4, c.weight_numel, device="cuda") * 0.1
    bias = torch.randn(c.weight_numel, device="cuda") * 0.1

    def run(compact, x, owned, v, idx):
        radius = v.square().sum(-1, keepdim=True)
        cut = (-radius / 3).exp()
        basis = radius.expand(-1, layer.num_radial_basis)
        w, wi = rep.o2_angular_basis(v)
        if compact:
            radial = ((radius, "edge"), (x[:, :1], "source"), (x[:, 1:2], "target"))
            y = stream(
                c,
                x,
                radial,
                projection,
                bias,
                idx,
                cut,
                w,
                wi,
                basis,
                radial_network=hidden,
                backend="cuda",
                num_nodes=owned.shape[0],
            )
        else:
            terms = torch.cat((radius, x[idx[0], :1], x[idx[1], 1:2]), 1)
            y = c(x, hidden(terms) @ projection + bias, idx, cut, w, wi, basis)[
                : owned.shape[0]
            ]
        dx, dv = torch.autograd.grad(y.square().sum(), (x, v), create_graph=True)
        (mixed,) = torch.autograd.grad(dv.square().sum(), (x,))
        return y, dx, -dv, mixed

    def joint(x, owned, v, idx):
        return run(True, x, owned, v, idx)

    def inputs(n, r, e):
        ids = torch.arange(e, device="cuda")
        return (
            torch.randn(n, layer.irreps_in.dim, device="cuda").requires_grad_(),
            torch.empty(r, device="cuda"),
            torch.randn(e, 3, device="cuda").requires_grad_(),
            torch.stack(((ids + n - 1) % n, ids % r)),
        )

    # Equality in the example must not specialize away the separate target view.
    values = inputs(7, 7, 11)
    dimensions = (("senders", 7, 15, 7), ("owners", 2, 7, 7), ("edges", 8, 30, 11))
    n, r, e = [
        ShapeVar(name, min=lo, max=hi, optimization_hint=hint)
        for name, lo, hi, hint in dimensions
    ]
    spec = ShapesSpec(
        ParamsSpec(
            {
                "x": TensorSpec([n, None]),
                "owned": TensorSpec([r]),
                "v": TensorSpec([e, None]),
                "idx": TensorSpec([None, e]),
            }
        )
    )
    graph = make_fx(
        joint, tracing_mode="fake", _allow_non_fake_inputs=True, dynamic_shapes=spec
    )(*values)
    ops = {node.target for node in graph.graph.nodes}
    assert torch.ops.atomfuse.tece_interaction.default in ops
    assert torch.ops.atomfuse.tece_contraction.default in ops
    n, r, e = [torch.export.Dim(name, min=lo, max=hi) for name, lo, hi, _ in dimensions]
    ep = torch.export.export(
        graph,
        tuple(z.detach() for z in values),
        strict=True,
        dynamic_shapes=({0: n}, {0: r}, {0: e}, {1: e}),
    )
    package = compile_and_package(ep, package_path=str(tmp_path / "rotary-owned.pt2"))
    runner = torch._inductor.aoti_load_package(package)
    for case in (values, inputs(12, 4, 19)):
        expected = run(False, *case)
        actual = runner(*(z.detach() for z in case))
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-7)
        if case[0].shape[0] != case[1].shape[0]:
            assert expected[1][case[1].shape[0] :].count_nonzero()


def test_frozen_endpoint_adjoint_layout():
    from atomfuse.models.tace.tece_oam_rra.expressions import (
        packed_layout,
        paired_features,
    )
    from atomfuse.models.tace.tece_oam_rra.force import adjoint_programs
    from atomfuse.models.tace.tece_oam_rra.frame import (
        ENDPOINT_MATRIX,
        lower_endpoint,
        lower_endpoint_matrix,
    )
    from equivariantx.utils.frame_program import rotate
    from equivariantx.utils.metadata import parse_metadata
    from equivariantx.utils.program import Program

    p = Program()
    p.constant(64, 0.5)
    s, t = p.input(0, "source", 1600), p.input(0, "target", 1600)
    w = p.input(5, "edge", 165)
    x = paired_features(p, s, t, 25, 64)
    z = rotate(p, packed_layout(5, 4, 128), x, w, 25, 25, packed=True)
    seed = p.input(2, "edge", 3200)
    outs = p.adjoint((z,), (seed,), (0, 5))
    nodes = tuple(p.nodes)
    new = lower_endpoint(nodes, outs)
    changed = [i for i, (a, b) in enumerate(zip(nodes, new)) if a != b]
    assert len(changed) == 1
    (i,) = changed
    assert new[i][3][0][2] == ("frozen_endpoint_adjoint",)
    assert new[i][2][:2] == (seed, w)
    op, n, args, ids = nodes[i]
    wrong = (*nodes[:i], (op, n, args, ids[::-1]), *nodes[i + 1 :])
    assert lower_endpoint(wrong, outs) is wrong
    (matrix,) = [j for j, slot, kind in outs if (slot, kind) == (5, "edge")]
    frozen = repr((new, outs))
    full, tail = adjoint_programs(repr((frozen, frozen)))
    for spec in (full, tail):
        lowered, roots = parse_metadata(spec)
        assert roots == outs
        assert [j for j, (a, b) in enumerate(zip(new, lowered)) if a != b] == [matrix]
        assert lowered[matrix][3][0] == ENDPOINT_MATRIX
    op, n, args, data = new[matrix]
    wrong = (*new[:matrix], (op, n, args[::-1], data), *new[matrix + 1 :])
    for unmatched in (nodes, wrong):
        original = repr((unmatched, outs))
        assert lower_endpoint_matrix(original) == original


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)
def test_frozen_endpoint_adjoint_values():
    from atomfuse.models.tace.tece_oam_rra.frame import (
        endpoint_adjoint,
        endpoint_matrix_adjoint,
    )

    rng = torch.Generator(device="cuda").manual_seed(19)
    w = torch.randn(17, 330, generator=rng, device="cuda")[:, ::2]
    x = torch.randn(17, 25, 256, generator=rng, device="cuda")[:, :, ::2]
    order = [
        l * l + l + k
        for m in range(5)
        for k in ((0,) if m == 0 else (m, -m))
        for l in range(m, 5)
    ]
    y = x[:, torch.tensor(order).argsort()].double()
    blocks = []
    for l in range(5):
        d = 2 * l + 1
        off = l * (4 * l * l - 1) // 3
        mat = w[:, off : off + d * d].reshape(-1, d, d).double()
        blocks.append(mat.mT @ y[:, l * l : (l + 1) ** 2])
    expected = (
        torch.cat(blocks, 1).reshape(-1, 25, 2, 64).transpose(1, 2).reshape(17, 3200)
    )
    inp = x.flatten(1)
    out = torch.empty(17, 6400, device="cuda")[:, ::2]
    assert endpoint_adjoint(inp, w, out) is out
    torch.testing.assert_close(out.double(), expected, atol=3e-6, rtol=1e-5)
    assert endpoint_adjoint(inp[:0], w[:0]).shape == (0, 3200)
    src = torch.randint(7, (17,), device="cuda", generator=rng)
    dst = torch.randint(7, (17,), device="cuda", generator=rng)
    for offset in (0, 1):
        node = torch.randn(
            7 * 1600 + offset, dtype=torch.float32, device="cuda", generator=rng
        )[offset:].reshape(7, 25, 64)
        g = torch.randn(
            17 * 3200 + offset, dtype=torch.float32, device="cuda", generator=rng
        )[offset:].reshape(17, 3200)
        assert node.is_contiguous() and bool(node.data_ptr() % 16) == bool(offset)
        assert g.is_contiguous() and bool(g.data_ptr() % 16) == bool(offset)
        pair = torch.cat((node[src], node[dst]), -1).double()
        D = w.detach().double().requires_grad_()
        seeds = g.reshape(17, 25, 128)[:, torch.tensor(order).argsort()].double()
        objective = D.new_zeros(())
        for l in range(5):
            d = 2 * l + 1
            off = l * (4 * l * l - 1) // 3
            x_l = pair[:, l * l : (l + 1) ** 2]
            adj = seeds[:, l * l : (l + 1) ** 2]
            objective = (
                objective
                + ((D[:, off : off + d * d].reshape(-1, d, d) @ x_l) * adj).sum()
            )
        (ref,) = torch.autograd.grad(objective, D)
        dest = torch.empty(17, 330, device="cuda", dtype=torch.float32)[:, ::2]
        assert endpoint_matrix_adjoint(node, g, src, dst, dest) is dest
        torch.testing.assert_close(dest.double(), ref, atol=1.2e-5, rtol=5e-6)
        assert endpoint_matrix_adjoint(node, g[:0], src[:0], dst[:0]).shape == (0, 165)
    with pytest.raises(ValueError):
        endpoint_matrix_adjoint(node.double(), g, src, dst)
    with pytest.raises(ValueError):
        endpoint_matrix_adjoint(node, g, src.int(), dst)


def test_rra_throughput_selects_one_graph_for_available_workspace(monkeypatch):
    from contextlib import nullcontext

    pytest.importorskip("lammps.mliap.mliap_unified_abc")
    from atomfuse.models.tace.tece_oam_rra.lammps import (
        StreamedRRALammpsCalc,
        ThroughputRRALammpsCalc,
    )

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (70 << 30, 72 << 30))
    monkeypatch.setattr(
        StreamedRRALammpsCalc, "_initialize_device", lambda self, data: None
    )
    for n, selected, tiled in (
        (625, "native", False),
        (5000, "streamed", False),
        (13720, "streamed", False),
        (40000, "streamed", True),
    ):
        calc = object.__new__(ThroughputRRALammpsCalc)
        calc.package_filename, calc.package_bytes = "native", b"0"
        calc.streamed = "streamed", b"1"
        data = SimpleNamespace(nlocal=n, npairs=74 * n, elems=torch.empty(0))
        calc._initialize_device(data)
        assert calc.package_filename == selected
        assert calc.needs_tiles(data) is tiled

    calc = object.__new__(ThroughputRRALammpsCalc)
    calc.package_filename, calc.package_bytes = "native", b"0"
    calc.saved, calc.streamed = ("saved", b"1"), ("streamed", b"2")
    calc.device, calc.initialized, calc.receiver = torch.device("cpu"), True, None
    data = SimpleNamespace(nlocal=40, npairs=74 * 40, elems=torch.empty(0))
    calc._initialize_device(data)
    calls, unloads = [], []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: unloads.append(calc.graph_mode)
    )
    monkeypatch.setattr(
        StreamedRRALammpsCalc,
        "compute_forces",
        lambda self, _: calls.append(self.graph_mode),
    )
    for n in (40, 625, 40, 13720, 5000):
        data.nlocal, data.npairs = n, 74 * n
        calc.compute_forces(data)
    assert calls == ["indexed", "saved", "saved", "streamed", "streamed"]
    assert unloads == ["indexed", "saved"]


def test_rotary_force_export_passes_saved_primals_to_its_pullback():
    from torch.fx.experimental.proxy_tensor import make_fx

    from atomfuse.models.tace.tece_oam_rra.force import (
        capped_program,
        saved_interaction,
        saved_nodes,
    )
    from equivariantx.utils.program import Program
    from tace.models.compile.aot import custom_ops_libs_from_model

    p = Program()
    specs = (
        (2, "source"),
        (2, "edge"),
        (2, "shared"),
        (2, "shared"),
        (1, "edge"),
        (1, "edge"),
        (1, "edge"),
    )
    x, c, *_ = [p.input(i, kind, width) for i, (width, kind) in enumerate(specs)]
    h = p.unary("silu", x)
    score = p.slice(c, 0, 1)
    gate = p.scale(p.unary("silu", c), 1.67)
    value = p.product((h, h, x, gate, x, p.constant(1, 0)), (1, (2,) * 6, ()), 5)
    base = tuple(p.nodes), score, value, specs, 1, 2, 1e-12
    assert saved_nodes(base) == (score, c, h)
    metadata = repr((repr((0, 0, 2, 1)), base))

    def force(source, target, values):
        y = saved_interaction(metadata, source, target, values)[0]
        return y, torch.autograd.grad(y.sum(), (values[0], values[1], values[4]))

    source = torch.empty(7, dtype=torch.long, device="meta")
    target = torch.empty_like(source)
    shapes = ((3, 1, 2), (7, 2), (2,), (2,), (7, 1), (7, 1), (7, 1))
    values = [
        torch.empty(s, device="meta", requires_grad=i in (0, 1, 4))
        for i, s in enumerate(shapes)
    ]
    graph_module = make_fx(force)(source, target, values)
    libs = custom_ops_libs_from_model(graph_module)
    assert {
        "atomfuse.ops.tece",
        "atomfuse.models.tace.tece_oam_rra.force",
    } <= libs
    for graph in (
        graph_module.graph,
        torch.export.export(graph_module, (source, target, values), strict=False)
        .run_decompositions()
        .graph_module.graph,
    ):
        calls = {n.target: n for n in graph.nodes if n.op == "call_function"}
        primal = calls[torch.ops.eqx_tece_rra.saved_interaction.default]
        pullback = calls[torch.ops.atomfuse.tece_contraction.default]
        assert [n.args for n in pullback.args[3][-3:]] == [
            (primal, i) for i in (3, 4, 5)
        ]

    metadata = capped_program(metadata, 2)
    graph = make_fx(force)(source, target, values)
    calls = {n.target: n for n in graph.graph.nodes if n.op == "call_function"}
    primal = calls[torch.ops.eqx_tece_rra.saved_interaction.default]
    assert [v.shape[0] for v in primal.meta["val"][3:]] == [7, 2, 2]
    assert torch.ops.eqx_tece_rra.expansion_pullback.default in calls


def _paired_channel_programs(channels, angular, radial, outputs, paths):
    """Equivalent packed and complementary EQX test layouts; no model dispatch."""
    packed = repr((2 * channels, (angular, radial, outputs), paths))
    entries = []
    for (i, j, k), coefficient in paths:
        entries.append(((i, -1, 2 * j, 2 * k), coefficient))
        entries.append(((-1, i, 2 * j + 1, 2 * k + 1), coefficient))
    split = repr(
        (channels, (angular, angular, 2 * radial, 2 * outputs), tuple(entries))
    )
    return packed, split


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rotary_split_radial_product(device, double_precision):
    """Each endpoint has its own coefficients; missing paths stay zero in all VJPs."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from equivariantx.ops.common.channel_product import local_product

    channels, angular, groups = 3, 4, 3
    paths = (((0, 1, 2), 0.5), ((3, 0, 2), -0.7), ((2, 0, 0), 1.2), ((2, 2, 1), 2.0))
    old, split = _paired_channel_programs(channels, angular, groups, angular, paths)
    for e in (0, 5):

        def features(shape):
            return torch.randn(shape, device=device, requires_grad=True)

        source, target = (features((e, angular, channels)) for _ in range(2))
        weights = features((e, groups, 2 * channels))
        actual = local_product(split, source, target, weights)
        padded = local_product(old, torch.cat((source, target), dim=-1), weights)
        pair = torch.cat((source, target), dim=-1)
        reference = (
            torch.zeros_like(pair)
            .index_add(
                1,
                torch.tensor([k for (_, _, k), _ in paths], device=device),
                torch.stack(
                    [
                        factor * pair[:, i] * weights[:, j]
                        for (i, j, _), factor in paths
                    ],
                    dim=1,
                ),
            )
            .flatten(1)
        )
        torch.testing.assert_close(actual, padded)
        torch.testing.assert_close(actual, reference)
        if e:

            def grads(y):
                first = torch.autograd.grad(
                    y.sin().sum(), (source, target, weights), create_graph=True
                )
                mixed = torch.autograd.grad(
                    sum(z.square().sum() for z in first), (source, target, weights)
                )
                return first, mixed

            torch.testing.assert_close(grads(actual), grads(reference))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA radial AOTInductor")
def test_rotary_split_radial_dynamic_aoti(tmp_path, subprocess_package_env):
    """Export the release-width primal, both edge VJPs and their full transpose."""
    import subprocess
    import sys

    from torch.fx.experimental.dynamic_spec import (
        ParamsSpec,
        ShapesSpec,
        ShapeVar,
        TensorSpec,
    )
    from torch.fx.experimental.proxy_tensor import make_fx

    from atomfuse.models.tace.tece_oam_rra.layout import local_orders
    from equivariantx.ops.common.channel_product import local_product
    from equivariantx.ops.compiler import compile_and_package

    groups = tuple(g for _, _, g in local_orders())
    _, meta = _paired_channel_programs(
        64, 25, 15, 25, tuple(((i, g, i), 1.0) for i, g in enumerate(groups))
    )

    def apply(fused, s, t, w, seed, vs, vt, vw):
        y = (
            local_product(meta, s, t, w)
            if fused
            else (torch.cat((s, t), -1) * w[:, groups]).flatten(1)
        )
        grad = torch.autograd.grad(y, (s, t, w), seed, create_graph=True)
        mixed = torch.autograd.grad(grad, (s, t, w, seed), (vs, vt, vw))
        return (y, *grad, *mixed)

    def joint(s, t, w, seed, vs, vt, vw):
        return apply(True, s, t, w, seed, vs, vt, vw)

    def inputs(e):
        return tuple(
            torch.randn(
                (e, *shape), device="cuda", dtype=torch.float32
            ).requires_grad_()
            for shape in [
                (25, 64),
                (25, 64),
                (15, 128),
                (3200,),
                (25, 64),
                (25, 64),
                (15, 128),
            ]
        )

    samples = inputs(17), inputs(43)
    edge = ShapeVar("edges", min=2, max=1024, optimization_hint=17)
    specs = ShapesSpec(
        ParamsSpec(
            {
                name: TensorSpec([edge] + [None] * (x.ndim - 1))
                for name, x in zip(
                    ("s", "t", "w", "seed", "vs", "vt", "vw"), samples[0]
                )
            }
        )
    )
    graph = make_fx(
        joint, tracing_mode="fake", _allow_non_fake_inputs=True, dynamic_shapes=specs
    )(*samples[0])
    dynamic = torch.export.Dim("edges", min=2, max=1024)
    exported = torch.export.export(
        graph,
        tuple(x.detach() for x in samples[0]),
        strict=True,
        dynamic_shapes=tuple({0: dynamic} for _ in samples[0]),
    )
    targets = [node.target for node in exported.graph.nodes]
    assert targets.count(torch.ops.eqx.local_channel_product.default) == 3
    assert torch.ops.aten.cat.default not in targets
    package = compile_and_package(
        exported, package_path=str(tmp_path / "rotary-split.pt2")
    )
    runner = torch._inductor.aoti_load_package(package)
    cases = []
    for sample in samples:
        cpu = tuple(x.detach().cpu() for x in sample)
        reference = apply(False, *(x.double().requires_grad_() for x in cpu))
        expected = tuple(y.detach().float() for y in reference)
        actual = runner(*(x.detach() for x in sample))
        torch.testing.assert_close(
            tuple(y.cpu() for y in actual), expected, rtol=2e-5, atol=2e-5
        )
        cases.append((cpu, expected))
    # Also exercise a real package load in a new process with just the EQX op
    # registration: the generated program must not need the AtomFuse model.

    torch.save(cases, tmp_path / "rotary-cases.pt")
    script = """import sys
sys.modules["tace"] = sys.modules["atomfuse"] = None
import torch, equivariantx
runner = torch._inductor.aoti_load_package(sys.argv[1])
for args, expected in torch.load(sys.argv[2], weights_only=True):
    values = runner(*(x.cuda() for x in args))
    torch.testing.assert_close(tuple(v.cpu() for v in values), expected, rtol=2e-5, atol=2e-5)
"""
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script,
            str(package),
            str(tmp_path / "rotary-cases.pt"),
        ],
        cwd=tmp_path,
        env=subprocess_package_env("equivariantx"),
        check=True,
        timeout=120,
    )


def test_rotary_edge_prefix_preserves_shared_receiver_adjoints():
    from atomfuse.models.tace.tece_oam_rra.expressions import (
        first_adjoint,
    )
    from atomfuse.models.tace.tece_oam_rra.force import (
        capped_program,
        edge_slots,
        saved_adjoint,
        saved_interaction,
    )
    from atomfuse.ops.torch import tece
    from equivariantx.utils.program import Program

    p = Program()
    specs = (
        (2, "source"),
        (2, "edge"),
        (1, "shared"),
        (1, "shared"),
        (1, "edge"),
        (1, "edge"),
        (1, "edge"),
    )
    x, c, *_ = [p.input(i, kind, w) for i, (w, kind) in enumerate(specs)]
    h, s = p.unary("silu", x), p.slice(c, 0, 1)
    w = p.unary("silu", c)
    spec = (1, (2,) * 6, (((0,) * 6, 1.0), ((1,) * 6, -0.5)))
    v = p.product((h, h, x, w, x, p.constant(1, 0)), spec, 5)
    base = tuple(p.nodes), s, v, specs, 1, 2, 1e-12
    meta = repr((repr((0, 0, 2, 1)), base))
    source = torch.tensor([0, 1, 2, 1, 0, 1, 2])
    target = torch.tensor([1, 1, 1, 2, 2, 0, 0])
    rng = torch.Generator().manual_seed(19)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    values = [
        rand(3, 1, 2),
        rand(7, 2),
        rand(1),
        rand(1),
        rand(7, 1).sigmoid(),
        rand(7, 1),
        rand(7, 1),
    ]
    values[4][0] = 0
    y, den, mx = tece.forward(meta, source, target, values, reference=True)
    args = [*values, y, den, mx, rand(*y.shape), rand(*den.shape)]
    active = (0, 1, 4)
    complete = tece.contraction_reference(
        first_adjoint(base, active), source, target, args
    )
    first = saved_adjoint(base, active, len(args))
    middle = saved_adjoint(base, active, len(args), count=2)
    tail = saved_adjoint(base, active, len(args), count=1)
    for coefficients, hidden in ((0, 0), (2, 2), (4, 2), (7, 0), (7, 7)):
        outputs = [torch.zeros_like(t) for t in complete]
        operands = [
            *args,
            values[1][:, :1],
            values[1][:coefficients],
            torch.nn.functional.silu(values[0].flatten(1))[source[:hidden]],
        ]
        for b, e, plan in (
            (0, hidden, first),
            (hidden, coefficients, middle),
            (coefficients, 7, tail),
        ):
            if e == b:
                continue
            slots, flags = edge_slots(plan)
            partial = tece.contraction_reference(
                plan,
                source[b:e],
                target[b:e],
                [v[b:e] if i in slots else v for i, v in enumerate(operands)],
            )
            for out, edge, grad in zip(outputs, flags, partial, strict=True):
                (out[b:e] if edge else out).add_(grad)
        for got, want in zip(outputs, complete, strict=True):
            torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)
        if torch.cuda.is_available():
            cuda_values = [
                t.cuda().requires_grad_(i in active) for i, t in enumerate(values)
            ]
            result = saved_interaction(
                capped_program(meta, (coefficients, hidden)),
                source.cuda(),
                target.cuda(),
                cuda_values,
            )
            torch.testing.assert_close(result[0].cpu(), y)
            assert [t.shape[0] for t in result[3:]] == [
                len(source),
                coefficients,
                hidden,
            ]
            assert all(
                t.untyped_storage().nbytes() == t.numel() * t.element_size()
                for t in result[3:]
            )
            gradients = torch.autograd.grad(
                result[:2],
                [cuda_values[i] for i in active],
                [t.cuda() for t in args[-2:]],
            )
            for got, want in zip(gradients, complete, strict=True):
                torch.testing.assert_close(got.cpu(), want, rtol=1e-10, atol=1e-12)


def test_frozen_rotary_expansion_pairs_only_matching_cotangents():
    from torch.fx.experimental.proxy_tensor import make_fx

    from atomfuse.models.tace.tece_oam_rra.expansion import (
        lower_expansion,
        source,
        tile_factory,
    )
    from atomfuse.models.tace.tece_oam_rra.force import (
        indexed_expansion,
        saved_interaction,
        saved_nodes,
    )
    from equivariantx.utils.program import Program

    p = Program()
    h, c = p.input(0, "edge", 3520), p.input(1, "edge", 3040)

    def scale(x, a):
        return p.scale(p.unary("silu", x), a)

    g = scale(p.slice(h, 0, 640), 0.75)
    s = scale(p.slice(h, 640, 160), 1.25)
    w = scale(c, 1.5)
    meta = (32, (110, 110, 20, 95, 5, 45), (((12, 7, 3, 55, 2, 9), -0.25),))
    with pytest.raises(ValueError, match="path index"):
        source((*meta[:2], (((0, 0, 0, 95, 0, 0), 1.0),)), (1.0, 1.0, 1.0), False)
    y = p.product((h, h, g, w, s, p.constant(1, 0)), meta, 5)
    base = tuple(p.nodes), w, y, (), 4, 64, 1e-12
    lowered = lower_expansion(base, saved_nodes(base))
    desc = lowered[0][y][3][0]
    assert desc[2][-1] == (0.75, 1.5, 1.25)
    rows = [
        ("product", 3520, (0, 1, 6), (desc, 0, 4)),
        ("product", 3040, (0, 1, 8), (desc, 1, 4)),
        ("product", 3040, (0, 1, 6), (desc, 1, 4)),
    ]
    assert tile_factory(tuple(rows)).keywords["roles"] == {
        0: (0, 2),
        1: (1, None),
        2: (1, 0),
    }
    assert tile_factory(tuple(rows[:1])).keywords["roles"] == {0: (0, None)}
    bad = list(p.nodes)
    bad[g] = ("tanh", 640, (h,), ())
    assert lower_expansion((tuple(bad), *base[1:]), saved_nodes(base)) is None

    def indexed_force(h, c):
        y = indexed_expansion(repr(meta), (0.75, 1.5, 1.25), h, c)
        return y, torch.autograd.grad(y.sum(), (h, c))

    inputs = tuple(
        torch.empty((3, n), device="meta", requires_grad=True) for n in (3520, 3040)
    )
    indexed = make_fx(indexed_force)(*inputs)
    graph = torch.export.export(indexed, inputs, strict=False).run_decompositions()
    calls = {n.target for n in graph.graph.nodes}
    from tace.models.compile.aot import custom_ops_libs_from_model

    assert "atomfuse.models.tace.tece_oam_rra.force" in custom_ops_libs_from_model(
        indexed
    )
    assert torch.ops.eqx_tece_rra.indexed_expansion.default in calls
    assert torch.ops.eqx_tece_rra.indexed_expansion_vjp.default in calls

    def indexed_training(h, c, dy, vh, vc):
        y = indexed_expansion(repr(meta), (0.75, 1.5, 1.25), h, c)
        first = torch.autograd.grad(y, (h, c), dy, create_graph=True)
        return torch.autograd.grad(first, (h, c, dy), (vh, vc))

    second_inputs = (
        *inputs,
        inputs[0].new_empty((3, 1440)).requires_grad_(),
        torch.empty_like(inputs[0]),
        torch.empty_like(inputs[1]),
    )
    trace = make_fx(indexed_training)(*second_inputs)
    training_graph = torch.export.export(
        trace, second_inputs, strict=False
    ).run_decompositions()
    assert torch.ops.eqx_tece_rra.indexed_expansion_dual.default in {
        node.target for node in training_graph.graph.nodes
    }
    transposed = tuple(torch.empty((n, 3), device="meta").T for n in (3520, 3040, 1440))
    assert all(
        t.is_contiguous()
        for t in torch.ops.eqx_tece_rra.indexed_expansion_vjp(
            repr(meta), [0.75, 1.5, 1.25], *transposed
        )
    )

    from atomfuse.models.tace.tece_oam_rra.model import (
        RRAInteraction,
        enable_frozen_expansion,
    )

    layer = RRAInteraction.__new__(RRAInteraction)
    torch.nn.Module.__init__(layer)
    layer.rejector = SimpleNamespace(
        _eqx_update_metadata=repr(meta),
        projection_slices=((0, 640), (640, 160)),
        scalar_act=torch.nn.SiLU(),
        tensor_act=torch.nn.SiLU(),
    )
    frozen = torch.nn.Linear(1, 1).eval()
    frozen.readout_fn = SimpleNamespace(
        representation=SimpleNamespace(interactions=[None, layer])
    )
    with pytest.raises(ValueError, match="frozen evaluation"):
        enable_frozen_expansion(frozen)
    frozen.requires_grad_(False)
    layer.rejector.scalar_act = torch.nn.Tanh()
    enable_frozen_expansion(frozen)
    assert layer.frozen_expansion_scales is None
    layer.rejector.scalar_act = torch.nn.SiLU()
    enable_frozen_expansion(frozen)
    assert layer.frozen_expansion_scales == (1, 1, 1)
    layer.rejector.projection_slices = ((0, 32), (32, 160))
    enable_frozen_expansion(frozen)
    assert layer.frozen_expansion_scales is None

    score, value = p.slice(c, 0, 1), p.slice(y, 0, 2)
    specs = (
        (3520, "edge"),
        (3040, "edge"),
        (1, "shared"),
        (1, "shared"),
        (1, "edge"),
        (1, "edge"),
        (1, "edge"),
    )
    base = tuple(p.nodes), score, value, specs, 1, 2, 1e-12
    metadata = repr((repr((0, 0, 2, 1)), base))

    def force(indices, values):
        out = saved_interaction(metadata, indices, indices, values)[0]
        return torch.autograd.grad(out.sum(), (values[0], values[1]))

    indices = torch.empty(3, dtype=torch.long, device="meta")
    for dtype, expected in (
        (torch.float32, torch.ops.eqx_tece_rra.expansion_pullback.default),
        (torch.float64, torch.ops.atomfuse.tece_contraction.default),
    ):
        values = [
            torch.empty(
                (3 if k == "edge" else 1, w),
                device="meta",
                dtype=dtype,
                requires_grad=i in (0, 1),
            )
            for i, (w, k) in enumerate(specs)
        ]
        model = make_fx(force)(indices, values)
        graph = torch.export.export(
            model, (indices, values), strict=False
        ).run_decompositions()
        assert expected in {node.target for node in graph.graph.nodes}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA expansion")
@pytest.mark.parametrize("period", [10, 11])
def test_rotary_expansion_joint_input_adjoint(period):
    from torch.nn.functional import silu

    from atomfuse.models.tace.tece_oam_rra.expansion import (
        channel_copies,
        expansion,
        tile_factory,
    )
    from atomfuse.models.tace.tece_oam_rra.force import indexed_expansion
    from equivariantx.ops.common.cuda.execution import execution_plan
    from equivariantx.utils.program import Program

    meta = (
        32,
        (110, 110, 20, 95, 5, 45),
        tuple(
            (indices, weight)
            for k in range(45)
            for indices, weight in (
                ((k, k % period, k % 20, k, k % 5, k), -0.25),
                ((k, -1, -1, -1, -1, k), 1.0),
            )
        ),
    )
    scales = (0.75, 1.5, 1.25)
    assert channel_copies(meta) == (5 if period == 10 else 1)
    assert channel_copies((*meta[:2], meta[2][1:])) == 1
    for n in (0, 13):
        h, c = (
            torch.randn((n, width * 2), device="cuda")[:, ::2].requires_grad_()
            for width in (3520, 3040)
        )
        h3, w3 = h.reshape(n, 110, 32), c.reshape(n, 95, 32)
        k = torch.arange(45, device=h.device)
        expected = h3[:, k] - 0.25 * h3[:, k] * h3[:, k % period] * (
            silu(h3[:, k % 20]) * scales[0]
        ) * (silu(w3[:, k]) * scales[1]) * (silu(h3[:, 20 + k % 5]) * scales[2])
        dy = torch.randn_like(expected).reshape(n, 1440)
        (actual,) = expansion(meta, scales, h, c)
        torch.testing.assert_close(
            actual, expected.reshape(n, 1440), rtol=2e-6, atol=1e-6
        )
        if n:
            from atomfuse.models.tace.tece_oam_rra.expansion import (
                reference_expansion,
            )

            hh, cc, dy0, vh, vc = [
                (0.25 * torch.randn_like(x)).requires_grad_() for x in (h, c, dy, h, c)
            ]
            with torch.no_grad():
                hh[0, ::2] = 0
                cc[0, ::2] = 0

            def derivatives(fn, third):
                pairs = (hh, cc)
                first = torch.autograd.grad(fn(*pairs), pairs, dy0, create_graph=True)
                second = torch.autograd.grad(
                    first, (*pairs, dy0), (vh, vc), create_graph=third
                )
                if not third:
                    return second
                return torch.autograd.grad(
                    second, (*pairs, dy0, vh, vc), [torch.ones_like(x) for x in second]
                )

            for third in (False, True):
                refs = derivatives(
                    lambda x, w: reference_expansion(meta, scales, x, w), third
                )
                actuals = derivatives(
                    lambda x, w: indexed_expansion(repr(meta), list(scales), x, w),
                    third,
                )
                for got, want in zip(actuals, refs, strict=True):
                    torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
        gradients = torch.autograd.grad(expected, (h, c), dy.reshape(n, 45, 32))
        indexed = indexed_expansion(repr(meta), list(scales), h, c)
        torch.testing.assert_close(indexed, actual, rtol=0, atol=0)
        for result, ref in zip(
            torch.autograd.grad(indexed, (h, c), dy), gradients, strict=True
        ):
            torch.testing.assert_close(result, ref, rtol=3e-6, atol=1e-6)
        for out, ref in zip(expansion(meta, scales, h, c, dy), gradients, strict=True):
            torch.testing.assert_close(out, ref, rtol=3e-6, atol=1e-6)
        if n:
            for role in (0, 1):
                p = Program()
                args = tuple(
                    p.input(i, "edge", size)
                    for i, size in enumerate((3520, 3040, 1440))
                )
                description = (
                    32,
                    (110, 95, 45),
                    ("frozen_expansion", meta, *args[:2], scales),
                )
                root = p.product(args, description, role, 4)
                plan = execution_plan(repr((tuple(p.nodes), ((root, 0, "edge"),))))
                idx = torch.arange(n, device="cuda")
                tile = tile_factory(plan[0])(plan, [h, c, dy], idx, idx, 2, 9, {})
                torch.testing.assert_close(
                    tile.value(root), gradients[role][2:9], rtol=3e-6, atol=1e-6
                )


def test_frozen_rotary_endpoint_layout_and_radial_roles():
    from atomfuse.models.tace.tece_oam_rra.expressions import (
        packed_layout,
        paired_features,
    )
    from atomfuse.models.tace.tece_oam_rra.layout import (
        ORDER_WIDTHS,
        order_frames,
        order_slices,
        paired_layout,
        paired_tile,
    )
    from equivariantx.ops.common.cuda.execution import execution_plan
    from equivariantx.utils.frame_program import rotate
    from equivariantx.utils.program import Program

    p = Program()
    wigner = p.input(5, "edge", 165)
    source, target = (p.input(0, side, 1600) for side in ("source", "target"))
    alt = paired_features(p, target, source, 25, 64)
    rotate(p, packed_layout(5, 4, 128), alt, wigner, 25, 25, packed=True)
    assert paired_layout(tuple(p.nodes)) is None
    x = rotate(
        p,
        packed_layout(5, 4, 128),
        paired_features(p, source, target, 25, 64),
        wigner,
        25,
        25,
        packed=True,
    )
    weights, grad = p.input(1, "edge", 1920), p.input(2, "edge", 3200)
    radial = (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        9,
        10,
        11,
        12,
        13,
        12,
        13,
        14,
        14,
    )
    layout = (128, (25, 15, 25), tuple(((i, k, i), 1.0) for i, k in enumerate(radial)))
    products = [p.product((x, weights, grad), layout, role) for role in (2, 0, 1)]
    assert not order_slices(tuple(p.nodes), paired_layout(tuple(p.nodes)))
    slices = tuple(
        p.slice(products[0], sum(ORDER_WIDTHS[:m]), size)
        for m, size in enumerate(ORDER_WIDTHS)
    )
    nodes = tuple(p.nodes)
    assert paired_layout(nodes)[:2] == (x, dict(zip(products, (2, 0, 1))))
    assert order_slices(nodes, paired_layout(nodes)) == (products[0], x, slices)
    if not torch.cuda.is_available():
        return
    s = torch.tensor([1, 1, 0, 3, 1, 2], device="cuda")
    t = torch.tensor([0, 3, 1, 1, 2, 1], device="cuda")
    graph = execution_plan(
        repr((nodes, tuple((i, j, "edge") for j, i in enumerate((*products, x)))))
    )
    feats = torch.randn(4, 25, 64, device=s.device)
    w = torch.randn(len(s), 15, 128, device=s.device)
    d = torch.randn(len(s), 165, device=s.device)
    g = torch.randn(len(s), 25, 128, device=s.device)
    z = torch.cat((feats[s], feats[t]), dim=-1).double()
    blocks = []
    for l in range(5):
        dim = 2 * l + 1
        offset = l * (4 * l * l - 1) // 3
        blocks.append(
            d[:, offset : offset + dim * dim].double().reshape(-1, dim, dim)
            @ z[:, l * l : (l + 1) ** 2]
        )
    order = [
        blocks[l][:, l + k]
        for m in range(5)
        for k in ((m, -m) if m else (0,))
        for l in range(m, 5)
    ]
    local = torch.stack(order, 1).requires_grad_()
    radial_weights = w.double().requires_grad_()
    value = local * radial_weights[:, radial]
    dx, dw = torch.autograd.grad(value, (local, radial_weights), g.double())
    tile = paired_tile(nodes)(graph, [feats, w, g, None, None, d], s, t, 1, 5, {})
    for i, ref in zip((*products, x), (value, dx, dw, local), strict=True):
        torch.testing.assert_close(
            tile.value(i).double(), ref[1:5].flatten(1), rtol=3e-6, atol=5e-6
        )
    for section in (slice(1, 5), slice(2, 2)):
        inputs = (feats, d[section], s[section], t[section], w[section].flatten(1))
        outputs = order_frames(*inputs)
        assert all(v.is_contiguous() for v in outputs)
        torch.testing.assert_close(
            torch.cat(outputs, 1).double(),
            value[section].flatten(1),
            rtol=3e-6,
            atol=5e-6,
        )
        scalar, *bands = g[section].flatten(1).split(ORDER_WIDTHS, dim=1)
        part = scalar * 0.25
        grads = order_frames(*inputs, (part, scalar - part, *bands))
        with pytest.raises(ValueError, match="order blocks"):
            order_frames(*inputs, (part,))
        repeated = order_frames(*inputs, (part, scalar - part, *bands))
        assert all(torch.equal(a, b) for a, b in zip(grads, repeated, strict=True))
        for v, expected in zip(grads, (dx, dw), strict=True):
            torch.testing.assert_close(
                v.double(), expected[section].flatten(1), rtol=3e-6, atol=6e-6
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_frozen_rotary_degree_consumers():
    from atomfuse.models.tace.tece_oam_rra.expressions import (
        packed_layout,
        paired_features,
    )
    from atomfuse.models.tace.tece_oam_rra.layout import (
        paired_layout,
        paired_tile,
    )
    from equivariantx.ops.common.cuda.execution import TiledProgram, execution_plan
    from equivariantx.utils.frame_program import rotate
    from equivariantx.utils.program import Program

    p = Program()
    w = p.input(5, "edge", 165)
    x, y = (p.input(0, side, 1600) for side in ("source", "target"))
    rotate(
        p,
        packed_layout(5, 4, 128),
        paired_features(p, x, y, 25, 64),
        w,
        25,
        25,
        packed=True,
    )
    degrees = paired_layout(tuple(p.nodes))[2]
    combined = p.concatenate(
        tuple(p.slice(j, k + 2, 11) for k, j in enumerate(degrees))
    )
    nodes = tuple(p.nodes)
    graph = execution_plan(
        repr((nodes, tuple((i, k, "edge") for k, i in enumerate((combined, *degrees)))))
    )
    s = torch.tensor([1, 1, 0, 2, 0, 0], device="cuda")
    t = torch.tensor([0, 2, 2, 1, 1, 1], device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(42)
    h = torch.randn(3, 1600, device="cuda", generator=rng)
    frame = torch.randn(6, 165, device="cuda", generator=rng)

    def tiles(a, b, begin, end):
        args = (graph, [a, None, None, None, None, b], s, t, begin, end, {})
        return paired_tile(nodes)(*args), TiledProgram(*args)

    for begin, end in ((1, 5), (3, 4)):
        tile, ref = tiles(h, frame, begin, end)
        assert tile.degrees == degrees
        out = h.new_empty(end - begin, 88)[:, ::2]
        assert tile.value(combined, out) is out
        torch.testing.assert_close(out, ref.value(combined), atol=0, rtol=0)
        assert not tile.degrees
        for i in reversed(degrees):
            out = torch.empty_like(tile.values[i])
            assert tile.value(i, out) is out
            torch.testing.assert_close(out, ref.value(i), atol=0, rtol=0)

    tile, _ = tiles(h, frame, 2, 2)
    _, outputs = tile.expression_inputs(combined)
    assert not tile.degrees and all(x.size(0) == 0 for x in outputs)

    tile, _ = tiles(h, frame, 0, 1)
    tile.value(degrees[2])
    assert not set(tile.values).intersection(set(degrees) - {degrees[2]})
    saved = tile.values[degrees[2]]
    tile.value(combined)
    assert tile.values[degrees[2]] is saved
    for a, b in ((h.double(), frame.double()), (h, frame.T.contiguous().T)):
        tile, ref = tiles(a, b, 1, 5)
        assert not tile.degrees
        torch.testing.assert_close(
            tile.value(combined), ref.value(combined), atol=0, rtol=0
        )


def test_frozen_rotary_score_matches_complete_expressions_only():
    from atomfuse.models.tace.tece_oam_rra.score import (
        score_nodes,
        score_roles,
        template,
    )

    for reverse in (False, True):
        pattern, roots = template(reverse)
        nodes = list(pattern)
        nodes[15] = ("constant", 4, (), 0.125)
        nodes = tuple(nodes)
        assert len(score_roles(score_nodes(nodes, roots, reverse))) == len(roots)
        if reverse:
            assert score_nodes(nodes, roots[:-1], reverse) is nodes
        i = next(i for i, n in enumerate(nodes) if n[0] == "sin")
        permuted = (*nodes[:i], ("cos", *nodes[i][1:]), *nodes[i + 1 :])
        assert score_nodes(permuted, roots, reverse) is permuted
        edge_bias = (*nodes[:10], ("input", 320, (), (10, "edge")), *nodes[11:])
        assert score_nodes(edge_bias, roots, reverse) is edge_bias


def test_frozen_rotary_score_matches_node_projections():
    from atomfuse.models.tace.tece_oam_rra.score import (
        TAG,
        WIDTHS,
        projection_weights,
        use_node_projection,
    )
    from equivariantx.utils.program import Program

    p = Program()
    pair = p.input(0, "edge", 3200)
    matrices, projected = [], []
    for side in (1, 0):
        x = p.gather(
            pair, (a * 128 + side * 64 + c for a in range(25) for c in range(64))
        )
        offset = 0
        for m, width in enumerate(WIDTHS):
            rows = 2 if m else 1
            n = width // rows
            matrix = p.input(len(matrices) + 1, "shared", n * n)
            matrices.append(matrix)
            projected.append(p.matmul(p.slice(x, offset, width), matrix, rows, n, n))
            offset += width
    desc = (1, (*WIDTHS, *WIDTHS, 4), (TAG, False, 0, 0.0625))
    other = Program(p.nodes)
    p.product((*projected, p.constant(4, 0)), desc, 10)
    assert projection_weights(p, pair) == tuple(matrices)
    projected[0], projected[5] = projected[5], projected[0]
    other.product((*projected, other.constant(4, 0)), desc, 10)
    assert not projection_weights(other, pair)
    assert use_node_projection(400, 20000, 8 << 30)
    assert not use_node_projection(4000, 20000, 72 << 30)
    assert not use_node_projection(4000, 290000, 8 << 30)
    assert not use_node_projection(10, 100, 72 << 30)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_frozen_rotary_score_node_tables_and_pullback():
    from atomfuse.models.tace.tece_oam_rra.score import project_endpoints, score_outputs

    rng = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, device="cuda")

    h, d = rand(4, 25, 64), rand(8, 165) * 0.25
    weights = [
        rand((5 - m) * 64, (5 - m) * 64) * 0.04 for _ in range(2) for m in range(5)
    ]
    src = torch.tensor([1, 0, 1, 3, 1], device="cuda")
    dst = torch.tensor([3, 1, 3, 0, 1], device="cuda")
    tile = SimpleNamespace(
        begin=2,
        end=7,
        inputs=[h, None, None, None, None, d],
        source=src,
        target=dst,
        node_score_weights=tuple(range(10)),
        shared={},
        matrix=lambda i, *shape: weights[i][None],
    )
    projection = project_endpoints(tile)
    assert project_endpoints(tile)[0] is projection[0]
    blocks = []
    for side, endpoints in enumerate((dst, src)):
        rotated = []
        for l in range(5):
            dim, off = 2 * l + 1, l * (4 * l * l - 1) // 3
            wigner = d[2:7, off : off + dim * dim].reshape(-1, dim, dim)
            rotated.append(
                wigner.double() @ h[endpoints, l * l : (l + 1) ** 2].double()
            )
        for m in range(5):
            components = [
                torch.cat([rotated[l][:, l + s * m] for l in range(m, 5)], dim=1)
                @ weights[side * 5 + m].double()
                for s in ((1, -1) if m else (1,))
            ]
            blocks.append(torch.cat(components, dim=1).float())
    extras = [rand(320), rand(320), rand(len(src), 8), rand(8), rand(4)]
    for reverse in (False, True):
        if reverse:
            extras.append(rand(len(src), 4))
        ref = score_outputs([*blocks, *extras], 0.0625, reverse)
        result = score_outputs(extras, 0.0625, reverse, projection)
        for actual, expected in zip(result, ref, strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_frozen_rotary_score_and_all_input_derivatives():
    from atomfuse.models.tace.tece_oam_rra.score import (
        WIDTHS,
        score_outputs,
    )

    rng = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=rng)

    n, scale = 19, 0.0625
    q, k = ([rand(n, w) for w in WIDTHS] for _ in range(2))
    qb, kb, rad, rb, tau, seed = (
        rand(320),
        rand(320),
        rand(n, 8),
        rand(8),
        rand(4),
        rand(n, 4),
    )
    rad[0, 4:] = torch.tensor([-40.0, 0.0, 1e-7, 40.0], device="cuda") - rb[4:]
    inputs = (*q, *k, qb, kb, rad, rb, tau)
    actual = score_outputs(inputs, scale, False) + score_outputs(
        (*inputs, seed), scale, True
    )
    *blocks, radial = [x.double().requires_grad_() for x in (*q, *k, rad)]
    phase = (radial + rb.double())[:, 4:].tanh() * torch.pi
    parts = []
    for m in range(5):
        qr, kr = blocks[m], blocks[m + 5]
        if not m:
            part = (qr + qb.double()) * (kr + kb.double())
        else:
            qr, qi = qr.chunk(2, dim=1)
            kr, ki = kr.chunk(2, dim=1)
            phase_channels = (m * phase).repeat_interleave(16, dim=1).repeat(1, 5 - m)
            part = (qr * kr + qi * ki) * phase_channels.cos() + (
                qi * kr - qr * ki
            ) * phase_channels.sin()
        parts.append(part.reshape(n, -1, 4, 16).sum((1, 3)))
    y = sum(parts) * tau.double() * scale + (radial + rb.double())[:, :4]
    expected = (y, *torch.autograd.grad(y, (*blocks, radial), seed.double()))
    for x, v in zip(actual, expected, strict=True):
        torch.testing.assert_close(x.double(), v, rtol=2e-5, atol=5e-6)
    empty = (*[x[:0] for x in (*q, *k)], qb, kb, rad[:0], rb, tau, seed[:0])
    assert all(x.size(0) == 0 for x in score_outputs(empty, scale, True))


def test_rotary_output_frame_and_both_adjoints():
    from atomfuse.models.tace.tece_oam_rra.expressions import (
        packed_layout,
    )
    from atomfuse.models.tace.tece_oam_rra.frame import (
        OUTPUT_FRAME,
        lower_output,
        output_frame,
        scatter_frame,
    )
    from equivariantx.utils.frame_program import rotate
    from equivariantx.utils.program import Program

    program = Program()
    widths = (320, 512, 384, 256, 128)
    local = program.concatenate(
        [program.input(j, "edge", w) for j, w in enumerate(widths)]
    )
    matrix = program.input(6, "edge", 165)
    layout = packed_layout(5, 4, 64)
    value = rotate(program, layout, local, matrix, 25, 25, inverse=True, packed=True)
    different = rotate(
        program,
        layout,
        local,
        program.input(7, "edge", 165),
        25,
        25,
        inverse=True,
        packed=True,
    )
    nodes = tuple(program.nodes)
    assert lower_output(nodes, different) is nodes
    assert lower_output(nodes, value)[value] == (
        "product",
        1600,
        (local, matrix, local),
        (OUTPUT_FRAME, 2, 0),
    )
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(42)
    x = torch.randn(7, 25, 64, device=device, generator=rng).double().requires_grad_()
    d = torch.randn(7, 165, device=device, generator=rng).double().requires_grad_()
    g = torch.randn(7, 25, 64, device=device, generator=rng).double()
    order = [
        (l, l + k)
        for m in range(5)
        for k in ((m, -m) if m else (0,))
        for l in range(m, 5)
    ]
    parts = []
    for l, block in enumerate(d.split([j * j for j in (1, 3, 5, 7, 9)], 1)):
        width = 2 * l + 1
        parts.append(
            block.reshape(-1, width, width).mT
            @ x[:, [order.index((l, j)) for j in range(width)]]
        )
    y = torch.cat(parts, 1)
    dx, dd = torch.autograd.grad(y, (x, d), g)
    for role, (a, b, ref) in enumerate(((g, d, dx), (x, g, dd), (x, d, y))):
        got = output_frame(a.flatten(1).float(), b.flatten(1).float(), role)
        torch.testing.assert_close(got.double(), ref.flatten(1), rtol=3e-6, atol=5e-6)
    dest = x.new_empty((1600, 7)).T
    with pytest.raises(ValueError, match="destination"):
        output_frame(x.flatten(1).float(), d.float(), 2, dest)

    source = torch.tensor([3, 1, 3, 0, 2, 3, 2], device=device)
    target = torch.tensor([0, 1, 3, 3, 3, 0, 1], device=device)
    weight = torch.randn(7, 4, device=device, generator=rng)
    initial = torch.randn(5, 1600, device=device, generator=rng)
    result = initial.clone()
    scatter_frame(x.flatten(1).float(), d.float(), target, result, weight=weight)
    expected = initial.double().index_add(
        0, target, (y * weight.repeat_interleave(16, -1)[:, None]).flatten(1)
    )
    torch.testing.assert_close(result.double(), expected, rtol=4e-6, atol=6e-6)

    pair = torch.cat((x, -0.5 * x), -1).flatten(1).float()
    result = initial.clone()
    scatter_frame(pair, d.float(), target, result, source=source)
    expected = (
        initial.double()
        .index_add(0, source, y.flatten(1))
        .index_add(0, target, -0.5 * y.flatten(1))
    )
    torch.testing.assert_close(result.double(), expected, rtol=4e-6, atol=6e-6)
    saved = result.clone()
    scatter_frame(pair[:0], d[:0].float(), target[:0], result, source=source[:0])
    assert torch.equal(result, saved)
    with pytest.raises(ValueError, match="operands"):
        scatter_frame(pair, d.float(), target, result, weight=weight, source=source)


def test_rotary_attention_seed_match_requires_all_four_derivatives():
    from atomfuse.models.tace.tece_oam_rra.expressions import attention_seeds
    from atomfuse.models.tace.tece_oam_rra.frame import (
        ATTENTION_SEEDS,
        OUTPUT_FRAME,
        lower_attention_seeds,
    )
    from equivariantx.utils.metadata import parse_metadata
    from equivariantx.utils.program import Program

    p = Program()
    x, matrix, scores, cutoff = (
        p.input(slot, "edge", size)
        for slot, size in ((0, 1600), (6, 165), (12, 4), (4, 1))
    )
    stats = tuple(
        p.input(13 + j, "target", w) for j, w in enumerate((1600, 4, 4, 1600, 4))
    )
    p.product((x, x), (1, (1600, 1600), ("frozen_expansion",)), 1)
    y = p.product((x, matrix, x), OUTPUT_FRAME, 2)
    ds, dy, dc = attention_seeds(p, scores, y, stats, cutoff, 4, 64)
    dx, dw = (p.product((x, matrix, dy), OUTPUT_FRAME, j) for j in (0, 1))
    roots = tuple((j, k, "edge") for k, j in enumerate((ds, dc, dx, dw)))
    spec = repr((tuple(p.nodes), roots))
    rows, lowered_roots = parse_metadata(lower_attention_seeds(spec))
    assert lowered_roots == roots
    assert [rows[j][3][0][2] for j, _, _ in roots] == [
        (ATTENTION_SEEDS, k) for k in range(4)
    ]
    # A different cotangent cannot share this kernel even if its layout is identical.
    other = p.input(29, "target", 1600)
    rows = list(p.nodes)
    _, size, (_, dummy, _), data = rows[dw]
    rows[dw] = ("product", size, (x, dummy, other), data)
    different = repr((tuple(rows), roots))
    assert lower_attention_seeds(different) == different


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rotary_attention_seeds_match_autograd():
    from atomfuse.models.tace.tece_oam_rra.frame import (
        node_head_dot,
        rotated_attention_seeds,
    )

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(42)

    def draw(*shape):
        return 0.3 * torch.randn(
            *shape, dtype=torch.float64, device=device, generator=rng
        )

    target = torch.tensor([0, 1, 3, 0, 3, 3, 1], device=device)
    e, n = len(target), 5
    x, d, score = (
        draw(e, *shape).requires_grad_() for shape in ((25, 64), (165,), (4,))
    )
    cut = (
        torch.linspace(0, 1, e, device=device, dtype=torch.float64)
        .view(e, 1)
        .requires_grad_()
    )
    maximum = draw(n, 4)
    order = [
        (l, l + k)
        for m in range(5)
        for k in ((m, -m) if m else (0,))
        for l in range(m, 5)
    ]
    blocks = []
    for l, matrix in enumerate(d.split((1, 9, 25, 49, 81), 1)):
        dim = 2 * l + 1
        blocks.append(
            matrix.reshape(e, dim, dim).mT
            @ x[:, [order.index((l, j)) for j in range(dim)]]
        )
    value = torch.cat(blocks, 1).reshape(e, 25, 4, 16)
    exp = (score - maximum[target]).exp()
    denominator = torch.ones_like(maximum).index_add(0, target, exp * cut)
    y = x.new_zeros(n, 25, 4, 16).index_add(
        0, target, value * (exp * cut.square())[:, None, :, None]
    )
    y = y / denominator[:, None, :, None]
    g, gd = draw(n, 25, 4, 16), draw(n, 4)
    expected = torch.autograd.grad(
        (y * g).sum() + (denominator * gd).sum(), (score, cut, x, d)
    )
    head_dot = node_head_dot(
        y.detach().flatten(1).float(), g.reshape(n, 25, 64).float()
    )
    torch.testing.assert_close(
        head_dot.double(), (y * g).sum((1, 3)), atol=3e-6, rtol=3e-6
    )
    inputs = (x.flatten(1), d, score, cut, head_dot, denominator, maximum, g, gd)
    inputs = tuple(a.detach().float() for a in inputs)
    actual = rotated_attention_seeds(inputs, target)
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got.double(), ref.flatten(1), atol=4e-6, rtol=5e-6)
    empty = tuple(a[:0] for a in inputs[:4]) + inputs[4:]
    assert all(v.size(0) == 0 for v in rotated_attention_seeds(empty, target[:0]))
    with pytest.raises(ValueError, match="operands"):
        rotated_attention_seeds(inputs, target.int())


def test_rotary_saved_primals_respect_device_budget(monkeypatch):
    pytest.importorskip("lammps.mliap.mliap_unified_abc")
    from atomfuse.models.tace.tece_oam_rra.lammps import (
        StreamedRRALammpsCalc,
        ThroughputRRALammpsCalc,
    )

    monkeypatch.setattr(StreamedRRALammpsCalc, "_initialize_device", lambda *_: None)
    data = SimpleNamespace(nlocal=5000, npairs=375000, elems=torch.empty(0))
    for free, expected in ((70 << 30, "saved"), (48 << 30, "streamed")):
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda _, free=free: (free, 72 << 30)
        )
        calc = object.__new__(ThroughputRRALammpsCalc)
        calc.package_filename, calc.package_bytes = "native", b"0"
        calc.streamed, calc.saved = ("streamed", b"1"), ("saved", b"2")
        calc._initialize_device(data)
        assert calc.package_filename == expected
        assert not calc.needs_tiles(data)
    data.nlocal, data.npairs = 6655, 6655 * 74
    calc.workspace_budget = 71 << 30
    calc.graph_mode = "indexed"
    assert calc.graph_for(data) == "streamed"
    calc.primal_edge_limit = 393216
    assert calc.graph_for(data) == "saved"
    calc.workspace_budget = 65 << 30
    assert calc.graph_for(data) == "streamed"
    calc.workspace_budget = 70 << 30
    data.npairs = 540000
    assert calc.graph_for(data) == "streamed"
    calc.primal_edge_limit = (393216, 65536)
    assert calc.graph_for(data) == "saved"
    calc.workspace_budget = 32 << 30
    assert calc.graph_for(data) == "streamed"
    data.npairs = 6655 * 74
    calc.graph_mode = "streamed"
    assert calc.graph_for(data) == "streamed"
    calc.graph_mode, calc.primal_edge_limit = "indexed", None
    data.nlocal, data.npairs = 20, 1024
    assert calc.graph_for(data) == "indexed"
    calc.min_saved_edges = 1024
    assert calc.graph_for(data) == "saved"
    data.npairs -= 1
    assert calc.graph_for(data) == "indexed"
    data.npairs += 1
    calc.workspace_budget = 4 << 30
    assert calc.graph_for(data) == "indexed"
    update = SimpleNamespace(
        _eqx_metadata="valid",
        num_head=4,
        linear_up=SimpleNamespace(irreps_out=SimpleNamespace(dim=3520)),
        linear_coefs=SimpleNamespace(irreps_out=SimpleNamespace(dim=3040)),
        scalar_act=torch.nn.SiLU(),
    )
    from atomfuse.models.tace.tece_oam_rra.force import supports_saved_primals

    assert supports_saved_primals((update,))
    update.scalar_act = torch.nn.Tanh()
    assert not supports_saved_primals((update,))


def test_retained_edge_capacity():
    from atomfuse.models.tace.tece_oam_rra.force import saved_capacity

    assert [saved_capacity(n) for n in (0, 33, 8192, 9990, 23680, 262145)] == [
        0,
        33,
        8192,
        10240,
        24576,
        270336,
    ]
