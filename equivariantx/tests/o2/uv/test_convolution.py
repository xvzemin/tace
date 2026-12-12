"""Test channel-mixing O(2) convolution and its compiled execution."""

import pytest
import torch

import equivariantx as eqx
from equivariantx import o2
from equivariantx.ops.compiler import compile_and_package
from equivariantx.tests.utils.convolution import assert_native_autograd


class RadialConvolution(torch.nn.Module):
    """Small UV operator with explicit learned radial layers."""

    def __init__(
        self, backend="torch", radial_mode="last", channels=2, *, use_target=True
    ):
        super().__init__()
        frame = o2.LocalFrame(f"{channels}x0e+{channels}x1e+{channels}x1o")
        gate = o2.Gate(
            f"{channels}x0e+{channels}x0o",
            [torch.nn.SiLU(), torch.nn.Tanh()],
            f"{channels}x0o",
            [torch.nn.Tanh()],
            f"{channels}x1m",
        )
        self.up = o2.Linear(
            frame.irreps_out.scale_multiplicities(1 + use_target).regroup(),
            gate.irreps_in,
        )
        self.down = o2.Linear(gate.irreps_out, frame.irreps_out)
        self.conv = eqx.o2.UvO2TensorProductConv(
            frame,
            [self.up, self.down],
            [gate],
            frame,
            backend=backend,
            radial_mode=radial_mode,
            use_target=use_target,
        )
        self.radial = torch.nn.Sequential(
            torch.nn.Linear(3, 8),
            torch.nn.SiLU(),
            torch.nn.Linear(8, self.conv.weight_numel),
        )

    def forward(self, features, vectors, index, *, num_nodes=None):
        radius = vectors.norm(dim=-1, keepdim=True)
        basis = torch.cat((radius, radius.sin(), radius.cos()), dim=-1)
        return self.conv(
            features,
            None,
            basis,
            index,
            None,
            None,
            radius.sigmoid(),
            (self.up.weight, self.up.bias, self.down.weight, self.down.bias),
            vectors=vectors,
            radial_network=self.radial,
            num_nodes=num_nodes,
        )


def test_program_cache_releases_module():
    import gc
    import weakref

    layer = RadialConvolution("torch", "full").conv
    owner = weakref.ref(layer)
    layer.prepare_program(0, 0, False, True)
    layer.output_program(0, 0, False, True)
    layer.convolution_program(0, 0, False, True)
    del layer
    gc.collect()
    assert owner() is None


def test_equal_receivers_share_feature_gradient(double_precision):
    from torch.fx.experimental.proxy_tensor import make_fx

    module = RadialConvolution("torch", channels=1)
    index = torch.tensor([[4, 0, 3, 2, 1, 1], [0, 1, 4, 3, 2, 0]])
    x = torch.randn(5, module.conv.input_dim, requires_grad=True)
    vectors = torch.randn(index.shape[1], 3)

    def gradient(owners):
        def joint(x):
            y = module(x, vectors, index, num_nodes=owners)
            return torch.autograd.grad(y.square().sum(), x)[0]

        graph = make_fx(joint)(x)
        # Full-table gradients must not need a separate prefix slice backward
        # and addition when equality is statically known.
        ops = [
            n.target
            for n in graph.graph.nodes
            if n.op == "call_function"
            and isinstance(n.meta.get("val"), torch.Tensor)
            and n.meta["val"].shape == x.shape
        ]
        return joint(x), ops

    default, default_ops = gradient(None)
    explicit, explicit_ops = gradient(x.shape[0])
    assert explicit_ops == default_ops
    torch.testing.assert_close(explicit, default)


@pytest.mark.parametrize(
    "device,backend,reference",
    [
        ("cpu", "torch", True),
        ("cpu", "torch", False),
        ("cuda", "torch", False),
        ("cuda", "cuda", False),
    ],
)
@pytest.mark.parametrize(
    "geometry,use_target",
    [
        ("vectors", True),
        ("packed", True),
        ("dense", True),
        ("vectors", False),
        ("packed", False),
    ],
)
def test_bipartite_uv_o2(
    device, backend, reference, geometry, use_target, monkeypatch, double_precision
):
    """Use a compact receiver table, including for target-conditioned radial inputs."""
    from equivariantx.ops import config

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    model = RadialConvolution(backend, "full", use_target=use_target).to(device)
    oracle = RadialConvolution("torch", "full", use_target=use_target).to(device)
    oracle.load_state_dict(model.state_dict())
    index = torch.tensor([[6, 5, 6, 0, 1, 3], [0, 0, 1, 2, 2, 1]], device=device)

    def rand(*dims):
        return torch.randn(*dims, device=device, requires_grad=True)

    x = rand(7, model.conv.input_dim)
    src, dst = rand(7, 1), rand(7, 1)
    vectors = rand(index.shape[1], 3)

    def run(layer, local, rows, idx):
        v = vectors[: idx.shape[1]]
        radius = v.square().sum(-1, keepdim=True)
        wigner, inverse = None, None
        if geometry == "dense":
            wigner, inverse = layer.conv.wigner(v)
            inverse = (
                inverse * 1.01
            )  # an independently supplied matrix is authoritative
        if geometry == "packed":
            wigner = layer.conv.wigner.forward_packed(v)
        output = layer.conv(
            x,
            None,
            ((radius, "edge"), (src, "source"), (dst, "target")),
            idx,
            wigner,
            inverse,
            radius.sigmoid(),
            (layer.up.weight, layer.up.bias, layer.down.weight, layer.down.bias),
            vectors=v if geometry == "vectors" else None,
            radial_network=layer.radial,
            num_nodes=rows if local else None,
        )
        return output if local else output[:rows]

    # Also exercise the optimized whole-program Torch Wigner execution on CUDA.
    monkeypatch.setattr(config, "TORCH_EDGE_TILE_BYTES", 144)
    results = []
    for layer, compact, ref in ((model, True, reference), (oracle, False, True)):
        monkeypatch.setattr(config, "TORCH_REFERENCE", ref)
        y = run(layer, compact, 4, index)
        assert y.shape == (4, model.conv.output_dim) and not y[3].count_nonzero()
        variables = (x, vectors, src, dst, *layer.parameters())
        first = torch.autograd.grad(y.square().sum(), variables, create_graph=True)
        assert first[0][6].abs().sum() > 0
        if not use_target:
            assert not first[0][2].count_nonzero()  # Node 2 only receives.
        assert first[2][6].abs().sum() > 0 and not first[3][4:].count_nonzero()
        mixed = torch.autograd.grad(first[1].square().sum(), variables)
        results.append((y, first, mixed))
        for owners in (0, 4):
            empty = run(layer, compact, owners, index[:, :0])
            assert (
                empty.shape == (owners, model.conv.output_dim)
                and not empty.count_nonzero()
            )
    torch.testing.assert_close(*results, rtol=2e-8, atol=2e-8)


@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("radial_mode", ["last", "full"])
def test_transverse_functional(backend, radial_mode, monkeypatch, double_precision):
    from equivariantx.ops import config

    device = "cuda" if torch.cuda.is_available() else "cpu"
    module = RadialConvolution(backend, radial_mode).to(device)
    index = torch.tensor([[4, 1, 1, 3, 0], [1, 2, 0, 1, 0]], device=device)
    inputs = (
        torch.randn(5, module.conv.input_dim, device=device),
        torch.randn(5, 3, device=device),
    )
    directions = tuple(torch.randn_like(value) for value in inputs)

    def function(x, v):
        return module(x, v, index, num_nodes=3)

    actual = torch.func.jvp(function, inputs, directions)
    batched = tuple(torch.stack((value, value * 0.9)) for value in inputs)
    batch_actual = torch.vmap(function)(*batched)
    module.conv.backend = "torch"
    for frame in module.conv.transverse_frames:
        if frame is not None:
            frame.backend = "torch"
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)

    def padded(x, v):
        return module(x, v, index)[:3]

    torch.testing.assert_close(
        actual, torch.func.jvp(padded, inputs, directions), atol=2e-10, rtol=2e-10
    )
    torch.testing.assert_close(
        batch_actual, torch.vmap(padded)(*batched), atol=2e-10, rtol=2e-10
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AOTInductor package")
@pytest.mark.parametrize(
    "radial_mode,use_target", [("last", True), ("full", True), ("full", False)]
)
def test_transverse_aoti(
    radial_mode, use_target, tmp_path, monkeypatch, double_precision
):
    import os
    import subprocess
    import sys

    from torch.fx.experimental.proxy_tensor import make_fx

    from equivariantx.ops import config

    module = RadialConvolution("cuda", radial_mode, use_target=use_target).cuda()
    index = torch.tensor([[0, 1, 1, 2, 0], [1, 2, 0, 1, 0]], device="cuda")
    x = torch.randn(3, module.conv.input_dim, device="cuda", requires_grad=True)
    vectors = torch.randn(5, 3, device="cuda", requires_grad=True)
    names, parameters = zip(*module.named_parameters())

    def joint(x, vectors, *parameters):
        output = torch.func.functional_call(
            module, dict(zip(names, parameters)), (x, vectors, index)
        )
        energy = output.square().mean()
        force = -torch.autograd.grad(energy, vectors, create_graph=True)[0]
        gradients = torch.autograd.grad(
            energy + (force - 0.1).square().sum(), parameters
        )
        return energy, force, *gradients

    inputs = x, vectors, *parameters
    graph = make_fx(joint)(*inputs)
    assert (
        sum(
            node.target == torch.ops.eqx.edge_program.default
            for node in graph.graph.nodes
        )
        >= 3
    )
    exported = torch.export.export(graph, tuple(value.detach() for value in inputs))
    package = tmp_path / "transverse.pt2"
    compile_and_package(exported, package_path=str(package))
    module.conv.backend = "torch"
    for frame in module.conv.transverse_frames:
        if frame is not None:
            frame.backend = "torch"
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    cases = []
    for scale in (1.0, 0.8):
        values = tuple((value.detach() * scale).requires_grad_() for value in inputs)
        cases.append(
            {
                "inputs": tuple(value.detach().cpu() for value in values),
                "expected": tuple(value.detach().cpu() for value in joint(*values)),
            }
        )
    data = tmp_path / "cases.pt"
    torch.save(cases, data)
    script = """
import sys
import torch
import equivariantx
runner = torch._inductor.aoti_load_package(sys.argv[1])
for case in torch.load(sys.argv[2], weights_only=True):
    with torch.no_grad():
        actual = runner(*(value.cuda() for value in case['inputs']))
    torch.testing.assert_close(tuple(value.cpu() for value in actual), case['expected'], atol=1e-9, rtol=1e-9)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(package), str(data)],
        cwd=tmp_path,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tiled compilation")
@pytest.mark.parametrize("use_target", [True, False])
def test_bipartite_uv_o2_dynamic_aoti(
    use_target, tmp_path, monkeypatch, double_precision, aoti_threads
):
    from torch.fx.experimental.dynamic_spec import (
        ParamsSpec,
        ShapesSpec,
        ShapeVar,
        TensorSpec,
    )
    from torch.fx.experimental.proxy_tensor import make_fx

    from equivariantx.ops import config

    layer = RadialConvolution("cuda", channels=1, use_target=use_target).cuda()
    oracle = RadialConvolution("torch", channels=1, use_target=use_target).cuda()
    oracle.load_state_dict(layer.state_dict())

    def run(m, compact, x, owned, v, idx):
        radius = v.norm(dim=-1, keepdim=True)
        y = m.conv(
            x,
            None,
            torch.cat((radius, radius.sin(), radius.cos()), dim=1),
            idx,
            None,
            None,
            radius.sigmoid(),
            (m.up.weight, m.up.bias, m.down.weight, m.down.bias),
            vectors=v,
            radial_network=m.radial,
            num_nodes=owned.shape[0] if compact else None,
        )
        if not compact:
            y = y[: owned.shape[0]]
        dx, force = torch.autograd.grad(y.square().sum(), (x, v), create_graph=True)
        (mixed,) = torch.autograd.grad(force.square().sum(), (x,))
        return y, dx, force, mixed

    def joint(x, owned, v, idx):
        return run(layer, True, x, owned, v, idx)

    def inputs(n, r, e):
        ids = torch.arange(e, device="cuda")
        return (
            torch.randn(n, layer.conv.input_dim, device="cuda").requires_grad_(),
            torch.empty(r, device="cuda"),
            torch.randn(e, 3, device="cuda").requires_grad_(),
            torch.stack(((ids + n - 1) % n, ids % r)),
        )

    # The example has no ghosts; equality of the hints is not proof that the
    # independently declared source and receiver dimensions are always equal.
    values = inputs(7, 7, 11)
    dimensions = (("senders", 7, 15, 7), ("owners", 2, 7, 7), ("edges", 8, 30, 11))
    n, r, e = [
        ShapeVar(name, min=lo, max=hi, optimization_hint=hint)
        for name, lo, hi, hint in dimensions
    ]
    shape = ShapesSpec(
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
        joint, tracing_mode="fake", _allow_non_fake_inputs=True, dynamic_shapes=shape
    )(*values)
    assert (
        sum(
            node.target == torch.ops.eqx.edge_program.default
            for node in graph.graph.nodes
        )
        >= 3
    )
    n, r, e = [torch.export.Dim(name, min=lo, max=hi) for name, lo, hi, _ in dimensions]
    exported = torch.export.export(
        graph,
        tuple(z.detach() for z in values),
        strict=True,
        dynamic_shapes=({0: n}, {0: r}, {0: e}, {1: e}),
    )
    package = compile_and_package(
        exported, package_path=str(tmp_path / "bipartite.pt2")
    )
    runner = torch._inductor.aoti_load_package(package)
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    for vals in (values, inputs(12, 5, 18)):
        expected = run(oracle, False, *vals)
        actual = runner(*(v.detach() for v in vals))
        torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tiled compilation")
@pytest.mark.parametrize("compiler", ["inductor", "aoti"])
def test_full_radial_native_joint(compiler, tmp_path, monkeypatch, double_precision):
    from torch.fx.experimental.proxy_tensor import make_fx

    from equivariantx.ops import config

    module = RadialConvolution("cuda", "full").cuda()
    index = torch.tensor([[0, 1, 1, 2, 0], [1, 2, 0, 1, 0]], device="cuda")
    names, parameters = zip(*module.named_parameters())
    inputs = (
        torch.randn(3, module.conv.input_dim, device="cuda", requires_grad=True),
        torch.randn(5, 3, device="cuda", requires_grad=True),
        *parameters,
    )

    def joint(x, vectors, *parameters):
        output = torch.func.functional_call(
            module, dict(zip(names, parameters)), (x, vectors, index)
        )
        energy = output.square().mean()
        force = -torch.autograd.grad(energy, vectors, create_graph=True)[0]
        loss = energy + (force - 0.1).square().sum()
        return loss, force, *torch.autograd.grad(loss, parameters)

    graph = make_fx(joint)(*inputs)
    targets = {node.target for node in graph.graph.nodes}
    needs_path_kernel = any(
        len(blocks) > 1 and not rows
        for blocks, rows in zip(module.conv.path_scales, module.conv.scale_rows)
    )
    assert (torch.ops.eqx.path_scale.default in targets) == needs_path_kernel
    assert (
        sum(
            node.target == torch.ops.eqx.edge_program.default
            for node in graph.graph.nodes
        )
        >= 3
    )
    if compiler == "aoti":
        exported = torch.export.export(graph, tuple(value.detach() for value in inputs))
        package = compile_and_package(
            exported, package_path=str(tmp_path / "tiled.pt2")
        )
        run = torch._inductor.aoti_load_package(package)
    else:
        run = torch.compile(graph, fullgraph=True)
    module.conv.backend = "torch"
    for frame in module.conv.transverse_frames:
        if frame is not None:
            frame.backend = "torch"
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    for scale in (1.0, 0.8):
        values = tuple((value.detach() * scale).requires_grad_() for value in inputs)
        expected = joint(*values)
        with torch.no_grad():
            actual = run(*(value.detach() for value in values))
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize(
    "backend,reference", [("torch", False), ("torch", True), ("cuda", False)]
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("depth,use_target", [(1, True), (3, True), (0, False)])
@pytest.mark.parametrize(
    "mmax,magnetic,odd",
    [
        (0, False, False),
        (2, False, False),
        (2, True, True),
        (1, True, False),
    ],
)
def test_uv_o2_transverse(
    backend,
    device,
    reference,
    mmax,
    magnetic,
    odd,
    depth,
    use_target,
    double_precision,
    monkeypatch,
):
    from equivariantx.ops import config

    monkeypatch.setattr(config, "TORCH_REFERENCE", reference)
    monkeypatch.setattr(config, "TORCH_RECOMPUTE", not reference)
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    if backend == "cuda" and device == "cuda":
        import equivariantx.ops.common.cuda.execution as execution

        launch = execution.launch
        monkeypatch.setattr(
            execution, "launch", lambda *args: launch(*args, tile_size=5)
        )

    frame = o2.LocalFrame("2x0e+2x0o+2x1o+2x1e+2x2e+2x2o", mmax).to(device)
    scalars = frame.irreps_out.filter(keep=lambda ir_mul: ir_mul.ir.m == 0)
    tensors = frame.irreps_out.filter(keep=lambda ir_mul: ir_mul.ir.m > 0)
    gates = (
        o2.Irreps([(tensors.num_irreps, o2.Irrep("0o" if odd else "0e"))])
        if tensors
        else o2.Irreps("")
    )
    nonlinearities = [
        o2.Gate(
            scalars.scale_multiplicities(width),
            [
                torch.nn.Tanh() if ir.is_reflection_odd_scalar() else torch.nn.SiLU()
                for _, ir in scalars
            ],
            gates.scale_multiplicities(width),
            [torch.nn.Tanh() if odd else torch.nn.Sigmoid()] if tensors else [],
            tensors.scale_multiplicities(width),
        ).to(device)
        for width in range(1, depth + 1)
    ]
    inputs = frame.irreps_out.scale_multiplicities(1 + use_target + magnetic).regroup()
    linears, hidden = [], inputs
    for gate in nonlinearities:
        linears.append(o2.Linear(hidden, gate.irreps_in, biases=True).to(device))
        hidden = gate.irreps_out
    linears.append(o2.Linear(hidden, frame.irreps_out, biases=True).to(device))
    conv = eqx.o2.UvO2TensorProductConv(
        frame,
        linears,
        nonlinearities,
        frame,
        frame_edge=frame if magnetic else None,
        use_target=use_target,
        backend=backend,
    ).to(device)
    if backend == "cuda" and device == "cuda":
        from equivariantx.ops.torch.o2.uv import convolution as uv_convolution

        def no_full_edge_linear(*args, **kwargs):
            raise AssertionError("O(2) must keep channel maps inside edge tiles")

        monkeypatch.setattr(uv_convolution, "linear_blocks", no_full_edge_linear)
    parameters = tuple(p for module in linears for p in (module.weight, module.bias))
    rotation = o2.WignerD(2, 2, method="recursive", backend="torch").to(device)
    for edges in (8, 0):

        def rand(*shape):
            return (torch.randn(*shape, device=device) * 0.3).requires_grad_()

        # Exercise optional edge (e.g. magnetic) feature slots with halo-node
        # input, independently of the receiver count and edge count.
        owners = 4 if (magnetic and depth == 1) or not use_target else None
        senders = 6 if owners is not None else 4
        index = torch.stack(
            (
                torch.randint(senders, (edges,), device=device),
                torch.randint(4, (edges,), device=device),
            )
        )
        x, extra = (
            rand(senders, frame.input_dim),
            rand(edges, frame.input_dim) if magnetic else None,
        )
        vectors = (
            torch.cat(
                (
                    torch.eye(3),
                    -torch.eye(3),
                    torch.tensor([[1e-6, 1.0, -2e-6]]),
                    torch.randn(1, 3),
                )
            )
            .to(device)[:edges]
            .requires_grad_()
        )
        weights, cutoff = (
            rand(edges, conv.weight_numel),
            rand(edges, 1).sigmoid(),
        )
        wigner, inverse = rotation(vectors)
        local = [(frame.irreps_out, frame.to_local(x[index[0]], wigner))]
        if use_target:
            local.insert(0, (frame.irreps_out, frame.to_local(x[index[1]], wigner)))
        if magnetic:
            local.append((frame.irreps_out, frame.to_local(extra, wigner)))
        parts, offset = [], 0
        for mul, ir in inputs:
            value = torch.cat(
                [
                    value[:, s].reshape(edges, ir.dim, width)
                    for irreps, value in local
                    for (width, ir_in), s in zip(irreps, irreps.slices())
                    if ir == ir_in
                ],
                -1,
            )
            parts.append((value * weights[:, None, offset : offset + mul]).flatten(1))
            offset += mul
        message = torch.cat(parts, -1)
        for linear, gate in zip(linears, nonlinearities):
            message = gate(linear(message))
        message = linears[-1](message)
        message = message * cutoff
        expected = x.new_zeros(4, frame.input_dim).index_add(
            0, index[1], frame.to_global(message, inverse)
        )
        arguments = (
            x,
            vectors,
            weights,
            cutoff,
            *((extra,) if magnetic else ()),
        ) + tuple(p for module in linears for p in module.parameters())
        frames = [(conv, wigner, inverse), (conv, None, None)]
        if backend == "torch" and device == "cuda" and not reference:
            frames.append((conv, rotation.forward_packed(vectors), None))
            if not use_target and not nonlinearities and not magnetic:
                forced = o2.UvO2TensorProductConv(
                    frame,
                    linears,
                    [],
                    frame,
                    use_target=False,
                    backend=backend,
                    with_transverse=True,
                ).to(device)
                frames.append((forced, None, None))
        for layer, rotation_in, rotation_out in frames:
            transverse = rotation_in is None
            actual = layer(
                x,
                extra,
                weights,
                index,
                rotation_in,
                rotation_out,
                cutoff,
                parameters,
                vectors=vectors if transverse else None,
                num_nodes=owners,
            )
            torch.testing.assert_close(actual, expected, atol=3e-11, rtol=3e-10)
            if backend == "torch" and reference:
                assert_native_autograd(actual)
            a, b = actual, expected
            for order in range(3 if edges else 0):
                gradients = [
                    torch.autograd.grad(
                        value.sin().sum(),
                        arguments,
                        create_graph=True,
                        retain_graph=True,
                    )
                    for value in (a, b)
                ]
                for slot, (ga, gb) in enumerate(zip(*gradients)):
                    torch.testing.assert_close(
                        ga,
                        gb,
                        atol=3e-8,
                        rtol=3e-8,
                        msg=lambda message: (
                            f"transverse={transverse}, order={order + 1}, input={slot}: {message}"
                        ),
                    )
                a, b = [torch.cat([g.flatten() for g in gs]) / 30 for gs in gradients]
                if backend == "torch" and reference:
                    assert_native_autograd(a)


@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("geometry", ["vectors", "packed", "dense"])
def test_uv_o2_transverse_compile(backend, geometry, double_precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.compiler.reset()
    frame = o2.LocalFrame("2x0e+2x1e+2x1o").cuda()
    gate = o2.Gate(
        "2x0e+2x0o",
        [torch.nn.SiLU(), torch.nn.Tanh()],
        "2x0o",
        [torch.nn.Tanh()],
        "2x1m",
    ).cuda()
    up = o2.Linear(
        frame.irreps_out.scale_multiplicities(2).regroup(), gate.irreps_in
    ).cuda()
    down = o2.Linear(gate.irreps_out, frame.irreps_out).cuda()
    module = eqx.o2.UvO2TensorProductConv(
        frame, [up, down], [gate], frame, backend=backend
    ).cuda()
    rotation = o2.WignerD(1, 1, method="recursive").cuda()

    def evaluate(x, vectors, weights, cutoff, up_weight, down_weight, index):
        if geometry == "packed":
            wigner, inverse = rotation.forward_packed(vectors), None
        elif geometry == "dense":
            wigner, inverse = rotation(vectors)
        else:
            wigner = inverse = None
        return module(
            x,
            None,
            weights,
            index,
            wigner,
            inverse,
            cutoff,
            (up_weight, up.bias, down_weight, down.bias),
            vectors=vectors if geometry == "vectors" else None,
        )

    compiled = torch.compile(
        evaluate, backend="aot_eager", fullgraph=True, dynamic=True
    )
    for nodes, edges in ((4, 8), (5, 11), (3, 0), (0, 0)):
        x = torch.randn(nodes, frame.input_dim, device="cuda", requires_grad=True)
        vectors = torch.randn(edges, 3, device="cuda", requires_grad=True)
        weights = torch.randn(
            edges, module.weight_numel, device="cuda", requires_grad=True
        )
        cutoff = torch.rand(edges, 1, device="cuda", requires_grad=True)
        index = torch.randint(max(1, nodes), (2, edges), device="cuda")
        args = x, vectors, weights, cutoff, tuple(up.weight), tuple(down.weight), index
        actual, expected = compiled(*args), evaluate(*args)
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-10)
        gradients = [
            torch.autograd.grad(
                result.square().sum(),
                (x, vectors, weights, *up.weight, *down.weight),
            )
            for result in (actual, expected)
        ]
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, atol=2e-9, rtol=2e-9)
        if edges == 8:
            from torch.fx.experimental.proxy_tensor import make_fx

            def energy_forces(x, vectors, weights, cutoff, up_weight, down_weight):
                output = evaluate(
                    x,
                    vectors,
                    weights,
                    cutoff,
                    up_weight,
                    down_weight,
                    index,
                )
                energy = output.square().sum()
                forces = -torch.autograd.grad(energy, vectors, create_graph=True)[0]
                return energy, forces

            inputs = x, vectors, weights, cutoff, tuple(up.weight), tuple(down.weight)
            graph = make_fx(energy_forces)(*inputs)
            # This function has no intentional detach. make_fx inserts
            # detaches for saved activation outputs; remove them before
            # differentiating the force graph, as in model compilation.
            for node in list(graph.graph.nodes):
                if (
                    node.op == "call_function"
                    and node.target == torch.ops.aten.detach.default
                ):
                    node.replace_all_uses_with(node.args[0])
                    graph.graph.erase_node(node)
            graph.recompile()
            force_model = torch.compile(graph, backend="aot_eager", fullgraph=True)

            actual, expected = force_model(*inputs), energy_forces(*inputs)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, atol=2e-9, rtol=2e-9)
            gradients = [
                torch.autograd.grad(
                    energy + forces.square().sum(), (weights, *up.weight, *down.weight)
                )
                for energy, forces in (actual, expected)
            ]
            for a, b in zip(*gradients):
                torch.testing.assert_close(a, b, atol=2e-8, rtol=2e-8)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Tiled torch execution on CUDA"
)
def test_packed_radial_tiled_joint(monkeypatch, double_precision):
    from equivariantx.ops import config

    model = RadialConvolution("torch", "full").cuda()
    index = torch.tensor([[0, 1, 0, 2, 2, 0, 1], [2, 2, 0, 1, 1, 0, 0]], device="cuda")
    x = torch.randn(5, model.conv.input_dim, device="cuda", requires_grad=True)
    vectors = torch.randn(7, 3, device="cuda", requires_grad=True)
    basis = torch.randn(7, 3, device="cuda", requires_grad=True)
    variables = x, vectors, basis, *model.parameters()
    cutoff = vectors.square().sum(-1, keepdim=True).sigmoid()
    rotation = model.conv.wigner.forward_packed(vectors)
    parameters = model.up.weight, model.up.bias, model.down.weight, model.down.bias
    outputs = []
    monkeypatch.setattr(config, "TORCH_EDGE_TILE_BYTES", 144)
    for ordinary in (False, True):
        monkeypatch.setattr(config, "TORCH_REFERENCE", ordinary)
        outputs.append(
            model.conv(
                x,
                None,
                basis,
                index,
                rotation,
                None,
                cutoff,
                parameters,
                radial_network=model.radial,
            )
        )
    for _ in range(3):
        torch.testing.assert_close(*outputs, rtol=2e-9, atol=2e-9)
        seed = torch.randn_like(outputs[0]) * 0.1
        outputs = [
            torch.cat(
                [
                    g.flatten()
                    for g in torch.autograd.grad(
                        (y.sin() * seed).sum(), variables, create_graph=True
                    )
                ]
            )
            for y in outputs
        ]
    torch.testing.assert_close(*outputs, rtol=2e-9, atol=2e-9)


@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("radial_mode", ["last", "full"])
@pytest.mark.parametrize("width", [64, 128, 1024])
def test_radial_projection(backend, radial_mode, width, monkeypatch, double_precision):
    from equivariantx.ops import config
    from equivariantx.ops.common import radial as radial_ops

    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = "cuda" if backend == "cuda" else "cpu"
    frame = o2.LocalFrame("2x0e+2x1e+2x1o").to(device)
    gate = o2.Gate(
        "2x0e+2x0o",
        [torch.nn.SiLU(), torch.nn.Tanh()],
        "2x0o",
        [torch.nn.Tanh()],
        "2x1m",
    ).to(device)
    up = o2.Linear(
        frame.irreps_out.scale_multiplicities(2).regroup(), gate.irreps_in
    ).to(device)
    down = o2.Linear(gate.irreps_out, frame.irreps_out).to(device)
    module = eqx.o2.UvO2TensorProductConv(
        frame, [up, down], [gate], frame, backend=backend, radial_mode=radial_mode
    ).to(device)
    network = torch.nn.Sequential(
        torch.nn.Linear(3, width),
        torch.nn.SiLU(),
        torch.nn.Sequential(
            torch.nn.Linear(width, module.weight_numel), torch.nn.Tanh()
        ),
    ).to(device)
    x = torch.randn(3, frame.input_dim, device=device, requires_grad=True)
    vectors = torch.randn(5, 3, device=device, requires_grad=True)
    radial = torch.randn(5, 3, device=device, requires_grad=True)
    index = torch.randint(3, (2, 5), device=device)
    cutoff = torch.rand(5, 1, device=device)
    parameters = up.weight, up.bias, down.weight, down.bias
    materialized_widths = []
    original = radial_ops.radial_features

    def evaluate_hidden(*args, **kwargs):
        value = original(*args, **kwargs)
        materialized_widths.append(value.shape[-1])
        return value

    monkeypatch.setattr(radial_ops, "radial_features", evaluate_hidden)
    actual = module(
        x,
        None,
        radial,
        index,
        None,
        None,
        cutoff,
        parameters,
        vectors=vectors,
        radial_network=network,
    )
    assert materialized_widths == ([width] if radial_mode == "last" else [])
    module.backend = "torch"
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    expected = module(
        x,
        None,
        network(radial),
        index,
        None,
        None,
        cutoff,
        (up.get_weights(), up.bias, down.get_weights(), down.bias),
        vectors=vectors,
    )
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    variables = x, vectors, radial, *up.weight, *down.weight, *network.parameters()
    for _ in range(3):
        seed = torch.randn_like(actual) * 0.1
        gradients = [
            torch.autograd.grad(
                (value.sin() * seed).sum(), variables, create_graph=True
            )
            for value in (actual, expected)
        ]
        torch.testing.assert_close(*gradients, atol=1e-8, rtol=1e-8)
        actual, expected = [
            torch.cat([g.flatten() for g in values]) for values in gradients
        ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA precision modes")
@pytest.mark.parametrize("precision", ["float64", "float32", "tf32"])
def test_radial_force_precision(precision, monkeypatch, double_precision, request):
    from equivariantx.ops import config

    previous = torch.backends.cuda.matmul.allow_tf32
    request.addfinalizer(
        lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", previous)
    )
    torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
    dtype = torch.float64 if precision == "float64" else torch.float32
    module = RadialConvolution("cuda", "full", channels=32)
    module.radial = torch.nn.Sequential(
        torch.nn.Linear(3, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, module.conv.weight_numel),
    )
    module = module.cuda().to(dtype)
    rotation = o2.WignerD(1, 1, backend="torch", method="recursive").cuda().to(dtype)
    index = torch.randint(7, (2, 31), device="cuda")
    x = torch.randn(
        7, module.conv.input_dim, device="cuda", dtype=dtype
    ).requires_grad_()
    vectors = torch.randn(31, 3, device="cuda", dtype=dtype).requires_grad_()

    def evaluate():
        radius = vectors.norm(dim=-1, keepdim=True)
        basis = torch.cat((radius, radius.sin(), radius.cos()), dim=-1)
        output = module.conv(
            x,
            None,
            basis,
            index,
            rotation.forward_packed(vectors),
            None,
            radius.sigmoid(),
            (module.up.weight, module.up.bias, module.down.weight, module.down.bias),
            radial_network=module.radial,
        )
        energy = output.square().mean()
        force = -torch.autograd.grad(energy, vectors, create_graph=True)[0]
        loss = energy + (force - 0.1).square().mean()
        gradients = torch.autograd.grad(loss, (x, vectors, *module.parameters()))
        return output, force, *gradients

    actual = evaluate()
    module.conv.backend = "torch"
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    expected = evaluate()
    if precision == "tf32":
        for value, reference in zip(actual, expected):
            error = value - reference
            assert error.norm() <= 2e-3 * reference.norm() + 1e-7
            assert error.abs().max() <= 3e-3 * reference.abs().max() + 1e-7
    else:
        atol, rtol = (2e-10, 2e-10) if precision == "float64" else (3e-6, 3e-5)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    assert torch.backends.cuda.matmul.allow_tf32 == (precision == "tf32")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("promoted", [False, True])
@pytest.mark.parametrize("radial_mode", ["last", "full"])
def test_reference_bypasses_geometry_children(
    device, promoted, radial_mode, monkeypatch, double_precision
):
    from equivariantx.ops import config

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    dtype = torch.float32 if promoted else torch.float64
    tolerance = 3e-5 if promoted else 2e-10
    module = RadialConvolution("cuda", radial_mode).to(device=device, dtype=dtype)
    module.conv.backend = "torch"
    module.conv.wigner.backend = "cuda"
    reference = RadialConvolution("torch", radial_mode).to(device=device, dtype=dtype)
    reference.load_state_dict(module.state_dict())

    def forbidden(*args, **kwargs):
        raise AssertionError("The parent reference called a geometry child.")

    monkeypatch.setattr(module.conv.wigner, "forward_packed", forbidden)
    for frame in module.conv.transverse_frames:
        if frame is not None:
            monkeypatch.setattr(frame, "forward", forbidden)
            for coupling in frame.couplings.values():
                coupling.backend = "cuda"
                monkeypatch.setattr(coupling, "forward", forbidden)
    backends = {
        name: child.backend
        for name, child in module.named_modules()
        if hasattr(child, "backend")
    }
    for edges in (5, 0):
        index = torch.stack(
            (
                torch.arange(edges, device=device) % 3,
                (torch.arange(edges, device=device) + 1) % 3,
            )
        )
        inputs = (
            torch.randn(
                3, module.conv.input_dim, device=device, dtype=dtype
            ).requires_grad_(),
            (
                torch.randn(edges, 3, device=device, dtype=torch.float64) + 1
            ).requires_grad_(),
        )
        a, b = module(*inputs, index), reference(*inputs, index)
        torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)
        assert_native_autograd(a)
        for _ in range(3):
            gradients = [
                torch.autograd.grad(
                    value.sin().sum(), inputs, create_graph=True, allow_unused=True
                )
                for value in (a, b)
            ]
            gradients = [
                tuple(
                    torch.zeros_like(x) if g is None else g
                    for x, g in zip(inputs, values)
                )
                for values in gradients
            ]
            torch.testing.assert_close(*gradients, atol=tolerance, rtol=tolerance)
            a, b = [
                sum(g.sum() / max(1, g.numel()) for g in values)
                + sum(x.sum() * 0 for x in inputs)
                for values in gradients
            ]
            assert_native_autograd(a)
        tangents = tuple(torch.randn_like(x) for x in inputs)
        with torch.autograd.forward_ad.dual_level():
            duals = tuple(
                torch.autograd.forward_ad.make_dual(x, v)
                for x, v in zip(inputs, tangents)
            )
            actual = torch.autograd.forward_ad.unpack_dual(module(*duals, index))
        expected = torch.autograd.functional.jvp(
            lambda *args: reference(*args, index), inputs, tangents
        )
        assert actual.tangent is not None
        torch.testing.assert_close(
            tuple(actual), expected, atol=tolerance, rtol=tolerance
        )
        assert backends == {
            name: child.backend
            for name, child in module.named_modules()
            if hasattr(child, "backend")
        }
        assert config.TORCH_REFERENCE is True


def test_reference_mixed_children_dynamic_aoti(
    monkeypatch, tmp_path, double_precision, aoti_threads
):
    import os
    import subprocess
    import sys
    import zipfile

    from torch.fx.experimental.dynamic_spec import (
        ParamsSpec,
        ShapesSpec,
        ShapeVar,
        TensorSpec,
    )
    from torch.fx.experimental.proxy_tensor import make_fx

    from equivariantx.ops import config

    class ScalarConvolution(RadialConvolution):
        def __init__(self, backend):
            torch.nn.Module.__init__(self)
            frame = o2.LocalFrame("0e+1o", mmax=0)
            gate = o2.Gate(frame.irreps_out, [torch.nn.SiLU()], "", [], "")
            self.up = o2.Linear(
                frame.irreps_out.scale_multiplicities(2).regroup(), gate.irreps_in
            )
            self.down = o2.Linear(gate.irreps_out, frame.irreps_out)
            self.conv = eqx.o2.UvO2TensorProductConv(
                frame,
                [self.up, self.down],
                [gate],
                frame,
                backend=backend,
                radial_mode="full",
            )
            self.radial = torch.nn.Sequential(
                torch.nn.Linear(3, 2),
                torch.nn.SiLU(),
                torch.nn.Linear(2, self.conv.weight_numel),
            )

    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    module = ScalarConvolution("cuda").double()
    module.conv.backend = "torch"
    reference = ScalarConvolution("torch").double()
    reference.load_state_dict(module.state_dict())
    backends = {
        name: child.backend
        for name, child in module.named_modules()
        if hasattr(child, "backend")
    }
    names, parameters = zip(*module.named_parameters())

    def joint(layer, x, vectors, index, parameters):
        output = torch.func.functional_call(
            layer, dict(zip(names, parameters)), (x, vectors, index)
        )
        energy = output.square().sum() / 10
        force = -torch.autograd.grad(energy, vectors, create_graph=True)[0]
        loss = energy + (force - 0.1).square().sum() / 10
        return energy, force, *torch.autograd.grad(loss, parameters)

    def actual(x, vectors, index, *parameters):
        return joint(module, x, vectors, index, parameters)

    def expected(x, vectors, index, *parameters):
        return joint(reference, x, vectors, index, parameters)

    def inputs(edges):
        return (
            (torch.randn(3, module.conv.input_dim) / 5).requires_grad_(),
            (torch.randn(edges, 3) / 5 + 1).requires_grad_(),
            torch.stack((torch.arange(edges) % 3, (torch.arange(edges) + 1) % 3)),
        )

    values = (*inputs(7), *parameters)
    probe = actual(*values)
    assert torch.count_nonzero(probe[1]) > 0
    assert all(torch.count_nonzero(gradient) > 0 for gradient in probe[2:])
    edges = ShapeVar("edges", min=2, optimization_hint=7)
    shapes = ShapesSpec(
        ParamsSpec(
            {
                "x": TensorSpec([None, None]),
                "vectors": TensorSpec([edges, None]),
                "index": TensorSpec([None, edges]),
            }
        )
    )
    graph = make_fx(
        actual,
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
        dynamic_shapes=shapes,
    )(*values)
    oracle = make_fx(
        expected,
        tracing_mode="fake",
        _allow_non_fake_inputs=True,
        dynamic_shapes=shapes,
    )(*values)
    graph.graph.eliminate_dead_code()
    graph.recompile()
    assert not any("eqx." in str(node.target) for node in graph.graph.nodes)
    for count in (0, 1, 7, 11):
        batch = (*inputs(count), *parameters)
        torch.testing.assert_close(
            actual(*batch), expected(*batch), atol=2e-9, rtol=2e-9
        )
        if count >= 2:
            torch.testing.assert_close(
                graph(*batch), oracle(*batch), atol=2e-9, rtol=2e-9
            )
    dynamic_edges = torch.export.Dim("edges", min=2, max=16)
    arguments = tuple(x.detach() for x in values)
    dynamic_shapes = (
        None,
        {0: dynamic_edges},
        {1: dynamic_edges},
        *(None for _ in parameters),
    )
    exported = torch.export.export(
        graph,
        arguments,
        strict=True,
        dynamic_shapes=dynamic_shapes,
    )
    reference_program = torch.export.export(
        oracle,
        arguments,
        strict=True,
        dynamic_shapes=dynamic_shapes,
    )
    package = tmp_path / "reference.pt2"
    compile_and_package(exported, package_path=str(package))
    with zipfile.ZipFile(package) as archive:
        assert any(
            name.endswith((".so", ".dylib", ".dll", ".pyd"))
            for name in archive.namelist()
        )
        assert not any(name.endswith((".cubin", ".ptx")) for name in archive.namelist())
        source = "\n".join(
            archive.read(name).decode()
            for name in archive.namelist()
            if name.endswith(".cpp")
        )
        assert source and "eqx::" not in source
    torch.export.save(reference_program, tmp_path / "oracle.pt2")
    torch.save(
        (
            tuple(p.detach() for p in parameters),
            [tuple(x.detach() for x in inputs(n)) for n in (7, 11, 5)],
            [tuple(x.detach() for x in inputs(n)) for n in (0, 1, 17)],
        ),
        tmp_path / "inputs.pt",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys, torch
torch.set_num_threads(int(sys.argv[4]))
run = torch._inductor.aoti_load_package(sys.argv[1])
oracle = torch.export.load(sys.argv[2]).module()
weights, cases, invalid = torch.load(sys.argv[3], weights_only=True)
expected_weights = tuple(p.clone() for p in weights)
updates = 0
for inputs in cases:
    for _ in range(2):
        actual = run(*inputs, *weights)
        expected = oracle(*inputs, *expected_weights)
        torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-9)
        previous = weights
        if inputs[1].numel():
            assert torch.count_nonzero(actual[1]) > 0
            assert all(torch.count_nonzero(gradient) > 0 for gradient in actual[2:])
        weights = tuple(p - 0.001 * g for p, g in zip(weights, actual[2:]))
        if inputs[1].numel():
            assert any(not torch.equal(p, q) for p, q in zip(previous, weights))
            updates += 1
        expected_weights = tuple(p - 0.001 * g for p, g in zip(expected_weights, expected[2:]))
        torch.testing.assert_close(weights, expected_weights, atol=2e-9, rtol=2e-9)
for inputs in invalid:
    try:
        run(*inputs, *weights)
    except RuntimeError as error:
        assert ('too small' if inputs[1].shape[0] < 2 else 'too large') in str(error)
    else:
        raise AssertionError('The exported edge bounds were not enforced')
assert 'equivariantx' not in sys.modules and 'e3nn' not in sys.modules
print(f'{len(cases) * 2} steps checked, {updates} nonzero force/parameter updates')
""",
            str(package),
            str(tmp_path / "oracle.pt2"),
            str(tmp_path / "inputs.pt"),
            str(aoti_threads),
        ],
        cwd=tmp_path,
        env={
            **{key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
            "AOTI_RUNTIME_CHECK_INPUTS": "1",
        },
        capture_output=True,
        text=True,
        timeout=180,
    )
    (tmp_path / "independent.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert backends == {
        name: child.backend
        for name, child in module.named_modules()
        if hasattr(child, "backend")
    }
    assert config.TORCH_REFERENCE is True
