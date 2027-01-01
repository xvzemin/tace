"""Checkpoint contracts, force derivatives and training buckets for TACE models."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from e3nn import o3

from equivariantx.o3.cgtp.convolution import O3TensorProductConv
from tace.execution.fusion.quadratic.angular import edge_attributes
from tace.execution.fusion.quadratic.convolution import bias_convolution
from tace.execution.fusion.quadratic.element import TaceLElementLinear
from tace.execution.fusion.quadratic.radial import (
    affine_heads,
    layer_radial,
    prepare_radial,
    project,
)
from tace.execution.released.tace_l import optimize as optimize_tace_l
from tace.execution.training.buckets import _efs_loss, _pack
from tace.models.linear import e3nnElementLinear
from tace.models.mlp import MLPV1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="release CUDA programs")
@pytest.mark.parametrize(
    ("checkpoint", "schedule"),
    [
        ("TACE-OAM-7M", "tace_7m"),
        ("TACE-OAM-L", "tace_l"),
        ("TECE-OAM-RRA-1.0", "tece_rra"),
    ],
)
def test_release_hessian_training(checkpoint, schedule):
    import numpy as np
    from ase import Atoms

    from tace.dataset.dataloader import collate_graphs, evaluation_batches
    from tace.dataset.graph import from_atoms
    from tace.dataset.quantity import KeySpecification
    from tace.execution.planner import prepare
    from tace.training.finetune import finetune
    from tace.training.loss import WeightedSumLoss
    from tace.training.loss.weighted_sum import evaluate_hessian
    from tace.training.metrics import SourceMetrics

    path = Path.home() / ".cache" / "tace" / f"{checkpoint}.pt"
    if not path.is_file():
        pytest.skip("no locally cached foundation checkpoint")
    targets = ["energy", "forces", "stress", "hessian"]
    model = finetune(
        {
            "finetune_from_model": str(path),
            "finetune": {"type": "full"},
            "dtype": {"model": "float32", "matmul": "ieee"},
            "loss": {"terms": [{"type": f"mse_{p}"} for p in targets]},
        }
    ).to("cuda")
    assert "hessian" in model.readout_fn.model_config["target_property"]
    fused = prepare(model, execution="fused")
    assert fused.execution_plan.schedule == schedule
    atoms = Atoms(
        "H2O",
        positions=[[0.15, 0.2, 0.32], [1.3, -0.46, 0.52], [1.04, 0.48, 0.17]],
        cell=[14] * 3,
        pbc=True,
    )
    structures = []
    for labeled in (False, True):
        if labeled:
            atoms.info["hessian"] = np.eye(9)
        structures.append(
            from_atoms(
                None,
                atoms,
                model.get_cutoff(),
                KeySpecification(),
                targets,
                [],
                neighborlist_backend="ase",
            )
        )
    torch.manual_seed(43)
    batch = collate_graphs(structures, hvp_num_vectors=1).to("cuda")
    objective = WeightedSumLoss([{"type": "mse_hvp_hessian"}])

    def evaluate(network):
        output = network(batch)
        grads = torch.autograd.grad(
            objective(output, batch), tuple(model.parameters()), allow_unused=True
        )
        return output["hvp"].detach(), torch.cat(
            [g.flatten() for g in grads if g is not None]
        )

    for displacement in (None, 0.003):
        if displacement:
            batch["hvp_displacement"] = displacement
        expected = evaluate(model)
        for actual, reference in zip(evaluate(fused), expected, strict=True):
            assert (
                torch.linalg.vector_norm(actual - reference)
                < (1e-4 if displacement else 1e-5) * reference.norm()
            )

    # Force a coordinate sweep on the CUDA replay path, with ordinary graphs
    # in the same sampler step but outside the differentiated batch.
    samples = [structures[0], *([structures[1]] * 3)]
    full = collate_graphs(samples, hvp_num_vectors=0).to("cuda")
    pred = fused.eval()(full)
    expected = WeightedSumLoss([{"type": "mse_hessian"}])(pred, full)
    reference = SourceMetrics("val", [], ["hessian"]).cuda()
    reference.update(pred, full)
    actual = SourceMetrics("val", [], ["hessian"]).cuda()
    loss, count = evaluate_hessian(
        fused, evaluation_batches(samples), objective, actual
    )
    assert count == len(samples)
    torch.testing.assert_close(loss, expected.double(), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        actual.compute(), reference.compute(), rtol=1e-4, atol=1e-6
    )


def test_rejects_unrelated_models():
    from tace.execution.planner import optimize_model as optimize
    from tace.execution.planner import plan

    model = torch.nn.Linear(64, 64, device="cpu")
    with pytest.raises(RuntimeError, match="requires an NVIDIA CUDA device"):
        optimize(model)
    with pytest.raises(ValueError, match="No execution plan"):
        plan(model)
    with pytest.raises(ValueError, match="TACE-L"):
        optimize_tace_l(torch.nn.Linear(64, 64))
    with pytest.raises(ValueError, match="memory_mode"):
        optimize_tace_l(torch.nn.Linear(64, 64), memory_mode="cached")


def test_shared_radial_projection_keeps_independent_heads_and_mixed_derivatives():
    from tace.execution.released.tace_7m import (
        project_radial_heads,
    )

    rng = torch.Generator().manual_seed(17)

    def tensor(*shape):
        return torch.randn(
            *shape, generator=rng, dtype=torch.float64, requires_grad=True
        )

    radial = tensor(5, 3)
    heads = [(tensor(3, k), tensor(4, k), tensor(4, k), tensor(k)) for k in (2, 4, 3)]
    source, target = torch.tensor([0, 2, 0, 2, 3]), torch.tensor([2, 0, 1, 1, 3])
    ref = tuple(
        torch.addmm(b, radial, w) + t[target] + s[source] for w, s, t, b in heads
    )
    packed = project_radial_heads(radial, heads, source, target)
    torch.testing.assert_close(packed, ref)
    operands = [radial, *(v for head in heads for v in head)]

    def derivatives(values):
        loss = sum(v.sin().sum() for v in values)
        first = torch.autograd.grad(loss, operands, create_graph=True)
        mixed = torch.autograd.grad(sum(x.square().sum() for x in first), operands)
        return first, mixed

    torch.testing.assert_close(derivatives(packed), derivatives(ref))


def test_stream_message_captures_its_force_adjoint():
    from torch.fx.experimental.proxy_tensor import make_fx

    from tace.execution.fusion.quadratic.tangent import stream_message

    def force_graph(x, y, r, idx):
        dummy = x.detach()
        z, d = stream_message(
            x,
            y,
            r,
            dummy,
            dummy,
            idx,
            idx,
            idx,
            idx,
            dummy,
            [dummy] * 10,
            1e-5,
            1e-5,
            "",
        )
        return torch.autograd.grad(z.square().sum() + d.square().sum(), (x, y, r))

    x, y, r = (torch.randn(7, width, requires_grad=True) for width in (64, 4, 1))
    inputs = (x, y, r, torch.arange(7))
    traced = make_fx(force_graph, tracing_mode="fake")(*inputs)
    exported = torch.export.export(traced, inputs)
    ops = {n.target for n in exported.graph.nodes if n.op == "call_function"}
    assert torch.ops.eqx_oam_l_tangent.stream_message.default in ops
    assert torch.ops.eqx_oam_l_tangent.vjp.default in ops


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA frozen message")
def test_streamed_heads_cross_tiles_and_match_released_message(monkeypatch, request):
    from equivariantx.utils.metadata import compact_metadata
    from tace.execution.fusion.quadratic import projection, radial_rows, tangent

    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_tf32
    request.addfinalizer(lambda: setattr(matmul, "allow_tf32", previous))
    matmul.allow_tf32 = False
    torch.manual_seed(13)
    spec = o3.TensorProduct(
        "64x0e",
        "0e",
        "64x0e",
        [(0, 0, 0, "uvu", True)],
        shared_weights=False,
        internal_weights=False,
    )
    conv = O3TensorProductConv(spec, backend="cuda")
    idx = torch.randint(0, 11, (2, 73), device="cuda")

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    x, y, r = (
        t.requires_grad_() for t in (rand(11, 64), rand(73, 1), rand(73, 1).double())
    )
    p = [
        rand(64, 192),
        rand(11, 192),
        rand(11, 192),
        rand(192),
        rand(192),
        rand(192),
        rand(64, 1),
        rand(1),
        rand(128, 64) / 12,
        rand(64),
    ]
    args = (
        x,
        y,
        r,
        rand(73, 64),
        rand(73, 64),
        *idx,
        *idx,
        x.detach(),
        p,
        1e-5,
        1e-5,
        compact_metadata(conv.kernel_metadata),
    )
    cot = rand(11, 64), rand(73, 1)

    def evaluate(op):
        z, d = op(*args)
        return z, d, *torch.autograd.grad((z, d), (x, y, r), cot)

    expected = evaluate(tangent.message)
    for tile in (4, 65_536):
        monkeypatch.setattr(tangent, "HEAD_TILE", tile)
        for got, ref in zip(evaluate(tangent.stream_message), expected, strict=True):
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=5e-5)
    monkeypatch.setattr(projection, "TILE", 8)
    for limit in (0, 44, 73):
        values = evaluate(lambda *args: projection.project(*args, limit)[:2])
        for got, ref in zip(values, expected, strict=True):
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=5e-5)

    # Repeated radial inputs have independent harmonics, destinations and force cotangents.
    reps = torch.arange(29, device="cuda")
    inv = torch.arange(73, device="cuda") % len(reps)
    monkeypatch.setattr(radial_rows, "tile_size", lambda n: 8)
    keys, order = torch.sort(inv // 8, stable=True)
    rows = [reps, inv, order, torch.searchsorted(keys, torch.arange(5, device="cuda"))]
    args = (
        x,
        y,
        r[reps][inv].detach().requires_grad_(),
        args[3][reps][inv],
        args[4][reps][inv],
        *(v[reps][inv] for v in idx),
        *idx,
        *args[9:],
    )
    r = args[2]
    expected = evaluate(tangent.message)
    actual = evaluate(lambda *a: radial_rows.row_project(*a, 73, rows)[:2])
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=5e-5)

    # Repeated image endpoints do not imply repeated radial or angular values.
    monkeypatch.setattr(radial_rows, "MIN_SEGMENT_EDGES", 1)
    monkeypatch.setattr(radial_rows, "MIN_IMAGE_ADJOINT_EDGES", 1)
    src, dst = idx % 3
    args = (*args[:7], src, dst, *args[9:])
    expected = evaluate(tangent.message)
    for limit in (37, 28):
        rows = list(radial_rows.segment_rows(r.detach(), *args[5:9], 11, limit))
        if limit == 37:
            assert len(rows[0]) == 29
            assert rows[-1].size(1) == 2
        else:
            assert not rows[1].numel()
        actual = evaluate(lambda *a: radial_rows.row_project(*a, limit, rows)[:2])
        for got, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=5e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA radial row plan")
def test_radial_rows_require_exact_distance_and_ordered_species():
    from tace.execution.fusion.quadratic.radial_rows import row_plan, tile_size

    keys = torch.arange(80_000, device="cuda") % 20_000
    source = keys // 2 % 2
    target = 1 - source
    base = (keys // 4 + 1).double()
    length = torch.where(keys % 2 == 0, base, torch.nextafter(base, base + 1))
    reps, inverse, order, offsets = row_plan(length[:, None], source, target, len(keys))
    torch.testing.assert_close(reps, torch.arange(20_000, device="cuda"))
    torch.testing.assert_close(inverse, keys)
    tile = tile_size(len(reps))
    for i, edges in enumerate(order.tensor_split(offsets[1:-1].cpu())):
        assert (inverse[edges] // tile == i).all()
    torch.testing.assert_close(
        order.sort().values, torch.arange(len(keys), device="cuda")
    )
    unique = torch.arange(len(keys), dtype=torch.float64, device="cuda")
    fallback = row_plan(unique, source, target, len(keys))
    assert fallback[0].numel() >= len(keys)
    assert all(not v.numel() for v in fallback[1:])


def test_tace_execution_capacity_retries_only_allocation_failures(monkeypatch):
    import io

    pytest.importorskip("lammps.mliap.mliap_unified_abc")
    from tace.execution.fusion.quadratic.receiver import (
        TiledLammpsCalc,
    )
    from tace.execution.inference.lammps.local_owner import LocalOwnerForceRunner

    buf = io.BytesIO()
    torch.save(torch.nn.Identity(), buf)
    calc = object.__new__(TiledLammpsCalc)
    calc.receiver_bytes = buf.getvalue()
    calc.device = torch.device("cpu")
    calc.force_graph = calc.model = object()
    batch = {"x": torch.randn(2)}
    cases = (
        ValueError("invalid graph"),
        RuntimeError("invalid kernel"),
        torch.OutOfMemoryError("test"),
    )
    for error in cases:

        def fail(self, batch, n, e):
            raise error

        monkeypatch.setattr(LocalOwnerForceRunner, "local_forces", fail)
        if not isinstance(error, torch.OutOfMemoryError):
            with pytest.raises(type(error), match="invalid"):
                calc.local_forces(batch, 2, 2)
            assert calc.model is not None
        else:
            monkeypatch.setattr(calc, "build_receiver", lambda model, **opts: model)
            assert calc.local_forces(batch, 2, 2) is batch
            assert calc.force_graph is calc.model is None

    from tace.execution.fusion.mixture.receiver import (
        SevenReceiverTiles,
    )
    from tace.execution.receiver import LayerwiseReceiver

    seven = object.__new__(SevenReceiverTiles)
    seven.tile = seven.capacity_limit = 4096
    widths = []

    for failure in (
        torch.OutOfMemoryError("tile"),
        RuntimeError("CUBLAS_STATUS_ALLOC_FAILED"),
    ):
        seven.tile = seven.capacity_limit = 4096
        widths.clear()

        def too_wide(self, batch, checkpoint):
            widths.append(self.capacity_limit)
            if self.capacity_limit > 1024:
                raise failure
            return batch

        monkeypatch.setattr(LayerwiseReceiver, "evaluate", too_wide)
        assert seven.evaluate(batch, False) is batch and widths == [4096, 1024]
    seven.tile = seven.capacity_limit = 4096

    def invalid(self, batch, checkpoint):
        raise RuntimeError("invalid receiver")

    monkeypatch.setattr(LayerwiseReceiver, "evaluate", invalid)
    with pytest.raises(RuntimeError, match="invalid receiver"):
        seven.evaluate(batch, False)
    assert seven.capacity_limit == 4096

    def full(self, batch, checkpoint):
        raise RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")

    monkeypatch.setattr(LayerwiseReceiver, "evaluate", full)
    with pytest.raises(torch.OutOfMemoryError, match="CUBLAS_STATUS_ALLOC_FAILED"):
        seven.evaluate(batch, False)
    assert seven.tile == seven.capacity_limit == 1024


def test_tace_execution_dispatch_rejects_missing_representation():
    from tace.execution.planner import plan, release_schedule

    other = SimpleNamespace(readout_fn=torch.nn.Identity())
    assert release_schedule(other)[0] is None
    with pytest.raises(ValueError, match="expected a TACE property adapter"):
        plan(other)


def test_frozen_radial_embedding_requires_matching_activation():
    from tace.execution.fusion.quadratic.tangent import radial_embedding
    from tace.models.radial import RadialBasis
    from tace.models.spherical.edge import NonLinearEdgeEmbedding

    rep = torch.nn.Module()
    rep.radial_basis = RadialBasis(num_basis=8, apply_cutoff=False)
    rep.edge_embedding = NonLinearEdgeEmbedding(
        num_elements=2, num_radial_basis=8, num_channel=64
    ).float()
    x = torch.randn(4, 8, requires_grad=True)
    edge = rep.edge_embedding
    expected = edge.act1(edge.radial_proj(x))
    actual = torch.nn.functional.silu(x @ radial_embedding(rep)) * edge.act1.acts[0].cst
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0],
        torch.autograd.grad(expected.sum(), x)[0],
    )
    edge.act1.acts[0].f = torch.nn.Tanh()
    assert radial_embedding(rep) is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip, reason="CUDA radial kernel"
)
def test_7m_receiver_primal_matches_radial_tangent():
    from tace.execution.fusion.mixture.tangent import distance_inputs
    from tace.execution.fusion.quadratic.tangent import radial_embedding
    from tace.models.radial import RadialBasis
    from tace.models.spherical.edge import NonLinearEdgeEmbedding

    rep = torch.nn.Module()
    rep.radial_basis = RadialBasis(num_basis=8, apply_cutoff=False)
    rep.edge_embedding = NonLinearEdgeEmbedding(
        num_elements=2, num_radial_basis=8, num_channel=128
    ).float()
    rep.cuda()
    r = torch.tensor([0, 1e-8, 1e-3, 0.87, 4.1, 6], dtype=torch.float64, device="cuda")[
        :, None
    ]
    weight = radial_embedding(rep)
    reference, derivative = distance_inputs(rep, r, weight)
    actual, unused = distance_inputs(rep, r, weight, dual=False)
    assert unused.numel() == 0
    assert derivative.shape == (len(r), 128) and derivative.isfinite().all()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)
def test_frozen_seven_reciprocal_rows_follow_geometry_and_topology():
    from tace.execution.fusion.mixture.reciprocal import pair_rows

    # Six unrelated two-way links, two different periodic images, a self image and a one-way link.
    src = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 14, 15], device="cuda"
    )
    dst = torch.tensor(
        [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 13, 12, 14, 16], device="cuda"
    )
    types = torch.zeros(17, dtype=torch.long, device="cuda")
    types[11] = 1
    rng = torch.Generator(device="cuda").manual_seed(214)
    f, df = (
        torch.randn(9, 64, device="cuda", generator=rng).repeat_interleave(2, 0)
        for _ in range(2)
    )
    order = torch.randperm(len(src), device="cuda", generator=rng)

    def validate(ids, inverse, y, dy):
        assert torch.equal(y[ids][inverse], y)
        assert torch.equal(dy[ids][inverse], dy)
        groups = inverse[order.argsort()]
        return groups[:12:2] == groups[1:12:2]

    for broken in range(3):
        if broken == 1:
            f[1, 0] += 1
        elif broken == 2:
            df[3, 1] += 1
        y, dy = (v[order].T.contiguous().T for v in (f, df))
        ids, inv = pair_rows(src[order], dst[order], types, y, dy)
        match = validate(ids, inv, y, dy)
        assert match[:5].sum() == 5 - broken and not match[5]
        assert inv[order.argsort()][12:].unique().numel() == 6

    # A topology update drops the reverse edge; changing the elements can disable reuse entirely.
    ids, inv = pair_rows(src[1:], dst[1:], types, f[1:], df[1:])
    assert torch.equal(f[1:][ids][inv], f[1:])
    assert (inv == inv[0]).sum() == 1
    assert (
        pair_rows(src, dst, torch.arange(len(types), device=src.device), f, df) is None
    )


def test_message_transpose_preserves_individual_path_layout_and_normalization():
    from equivariantx.o3 import TransposeIrrepsLayout
    from tace.execution.fusion.quadratic.convolution import (
        MessageTranspose,
    )
    from tace.models.linear import e3nnLinear

    raw = o3.Irreps("3x0e + 2x1o + 2x1o + 2x1o + 4x2e + 4x2e")
    linear = (
        e3nnLinear(
            raw.simplify(),
            o3.Irreps("5x0e + 3x1o + 2x2e"),
            bias=True,
        )
        .double()
        .requires_grad_(False)
    )
    layout = TransposeIrrepsLayout(raw, source="ir_mul", target="mul_ir")
    rng = torch.Generator().manual_seed(42)
    primal = torch.randn(
        7, raw.dim, generator=rng, dtype=torch.float64, requires_grad=True
    )
    cotangent = torch.randn(
        7, linear.irreps_out.dim, generator=rng, dtype=torch.float64
    )
    (expected,) = torch.autograd.grad(linear(layout(primal)), primal, cotangent)
    torch.testing.assert_close(
        MessageTranspose(linear, raw)(cotangent), expected, rtol=1e-12, atol=1e-12
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA receiver grouping")
def test_receiver_groups_follow_current_species_and_policy():
    pytest.importorskip("lammps.mliap.mliap_unified_abc")
    from tace.execution.fusion.quadratic.tiles import ReceiverTiles

    engine = SimpleNamespace(
        tile=1024,
        retain_messages=True,
        rep=SimpleNamespace(model_dtype=torch.float32, num_elements=3),
    )
    target = torch.arange(1031, device="cuda")
    edges = torch.stack((target.roll(1), target))
    for types in (target.remainder(3), target.remainder(5).clamp_max(2)):
        ReceiverTiles.plan(engine, types, edges)
        assert engine.coefficient_groups.keys() == {0}
        rows, owners = engine.coefficient_groups[0]
        valid = rows < 1024
        torch.testing.assert_close(rows[valid].sort().values, target[:1024])
        torch.testing.assert_close(
            types[rows[valid]], owners.repeat_interleave(16)[valid]
        )
    engine.retain_messages = False
    ReceiverTiles.plan(engine, types, edges)
    assert not engine.coefficient_groups


def test_receiver_models_only_share_compatible_callbacks():
    from tace.execution.fusion.affine_receiver import AffineOAMReceiver
    from tace.execution.fusion.mixture.receiver import (
        SevenReceiverTiles,
    )
    from tace.execution.fusion.rotary.receiver import RRAReceiver
    from tace.execution.receiver import LayerwiseReceiver

    assert issubclass(SevenReceiverTiles, AffineOAMReceiver)
    assert not issubclass(RRAReceiver, AffineOAMReceiver)
    assert RRAReceiver.plan is LayerwiseReceiver.plan
    assert AffineOAMReceiver.plan is LayerwiseReceiver.plan
    assert not hasattr(RRAReceiver, "edge_vjp")
    assert not hasattr(SevenReceiverTiles, "domain_tape")


def test_receiver_full_graph_storage_bound(monkeypatch):
    pytest.importorskip("lammps.mliap.mliap_unified_abc")
    from tace.execution.fusion.affine_receiver import AffineOAMReceiver
    from tace.execution.fusion.quadratic.tiles import ReceiverTiles
    from tace.execution.receiver import LayerwiseReceiver

    state = torch.empty(3, 7)
    vectors = torch.empty(11, 3, dtype=torch.float64)
    edge_index = torch.empty(2, 11, dtype=torch.int64)
    inverse = torch.empty(11, dtype=torch.int64)
    engine = SimpleNamespace(
        state_template=state,
        readout_widths=[1, 2],
        state_widths=(7, 9),
    )
    # Only count actual buffers: node state, its cotangent, output cotangent,
    # both COO matrices, unique's inverse indices, vectors and their cotangents.
    edges = 2 * edge_index.nbytes + inverse.nbytes + 2 * vectors.nbytes
    assert LayerwiseReceiver.full_graph_min_bytes(engine, 3, 11, 8) == (
        2 * state.nbytes + state.new_empty(3, 9).nbytes + edges
    )
    engine.readout_widths[0] = 7
    assert LayerwiseReceiver.full_graph_min_bytes(engine, 3, 11, 8) == edges

    receiver = object.__new__(ReceiverTiles)
    receiver.first = state
    receiver.readout_widths = [64] * 5
    receiver.rep = SimpleNamespace(
        irreps_outs=[SimpleNamespace(dim=d) for d in (2304, 2304, 2304, 2304, 64)]
    )
    # Budget left after allocating the graph and the force accumulator.
    assert receiver.domain_count(2_282_665, 55 << 30) == 8
    assert receiver.domain_count(4_705_960, 42 << 30) == 32
    assert receiver.domain_count(3, 1) == 3
    width = SimpleNamespace(
        linear_down=SimpleNamespace(irreps_out=SimpleNamespace(dim=2304))
    )
    receiver.rep.interactions = [width] * 5
    groups = [range(10000)] * 5
    assert receiver.domain_tile(groups, [[]] * 5, 80, 40 << 30) == 4096
    assert receiver.domain_tile(groups, [[]] * 5, 80, 4 << 30) == 1024
    assert receiver.domain_tile(groups, [[]] * 5, 1000, 40 << 30) == 1024
    receiver.domain_tile_limit = 2048
    assert receiver.domain_tile(groups, [None] * 5, 80, 40 << 30) == 2048

    from tace.execution.fusion.mixture.receiver import (
        ReceiverWorkspace,
        SevenReceiverTiles,
    )

    layout = ReceiverWorkspace(41984, 2048, 7552, 1920, 4)
    resident = layout.resident(1080000, 79920000)

    def fits(rows, degree, halo, available=63 << 30):
        active = layout.active(rows, rows * degree, halo)
        return layout.fits(resident + active, available, 72 << 30)

    assert fits(4096, 74, 10000)
    assert not fits(4096, 74, 10000, available=47 << 30)
    assert not fits(4096, 560, 10000)
    assert not fits(4096, 74, 150000)
    assert fits(2048, 200, 18000)

    seven = object.__new__(SevenReceiverTiles)
    seven.workspace = layout
    types = torch.empty(1080000, 0)
    index = torch.empty(1).expand(2, 79920000)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    for free, degree, sources, wide in (
        (63, 74, 10000, True),
        (47, 74, 10000, False),
        (63, 560, 10000, False),
        (63, 74, 150000, False),
    ):
        seven.capacity_limit, seven.last_capacity_tile = 4096, None
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda device: (free << 30, 72 << 30)
        )

        def plan(self, types, index, num_local=None):
            halo = range(sources * self.tile // 4096)
            edges = range(degree * self.tile)
            return [(None, halo, None, None, edges, None, range(self.tile))]

        monkeypatch.setattr(AffineOAMReceiver, "plan", plan)
        assert seven.plan(types, index)
        assert (seven.tile == 4096) == wide


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA execution contract")
@pytest.mark.parametrize("out", ["5x0e + 3x1o", "5x0e"])
def test_frozen_indexed_adjoint(out):
    layer = (
        e3nnElementLinear("8x0e + 6x1o", out, bias=True, num_elements=7)
        .double()
        .cuda()
        .requires_grad_(False)
    )
    inputs = torch.randn(
        9, layer.irreps_in.dim, device="cuda", dtype=torch.float64, requires_grad=True
    )
    types = torch.tensor([4, 2, 0, 2, 5, 3, 0, 4, 3], device="cuda")
    cot = torch.randn(
        9, layer.irreps_out.dim, device="cuda", dtype=torch.float64, requires_grad=True
    )

    def evaluate(function):
        y = function(inputs, types)
        (dx,) = torch.autograd.grad(y, inputs, cot, create_graph=True)
        (dy,) = torch.autograd.grad(dx.sum(), cot)
        return y, dx, dy

    expected = evaluate(layer)
    layer.__class__ = TaceLElementLinear
    layer.prepare_plan()
    for a, b in zip(evaluate(layer), expected, strict=True):
        torch.testing.assert_close(a, b)
    layer.prepare_force_tables()
    for a, b in zip(evaluate(layer), expected, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA execution contract")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_joint_species_projection_and_adjoint(dtype):
    from tace.execution.fusion.species_matrix import SpeciesProjection, species_order

    torch.manual_seed(42)
    types = torch.randint(4, (67,), device="cuda") * 2
    order, ends = species_order(types, 8)
    x = torch.randn(67, 4, 192, device="cuda", dtype=dtype, requires_grad=True)
    weights = [x.new_empty(8, 2 * n * 64).normal_() for n in (64, 128)]
    paths = tuple(
        (
            (0, i * 64 * 64, 0, 64, 64, d, 0.125),
            (0, i * 128 * 64, 0, 128, 64, d, 0.0625),
        )
        for i, d in enumerate((1, 3))
    )
    blocks = x.split((1, 3), dim=1)
    packed = torch.cat([block[order].flatten() for block in blocks]).view(len(x), -1)
    out = SpeciesProjection.apply(packed, paths, weights, order, ends)
    matrix = torch.cat(
        [
            weights[0].view(8, 2, 64, 64) * 0.125,
            weights[1].view(8, 2, 128, 64) * 0.0625,
        ],
        2,
    )
    ref = torch.cat(
        [
            (block.double() @ matrix[types, i].double()).transpose(1, 2).flatten(1)
            for i, block in enumerate(blocks)
        ],
        1,
    ).to(dtype)
    cot = torch.randn_like(out)
    tol = 5e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(out, ref, atol=tol, rtol=2 * tol)
    dx, expected = [torch.autograd.grad(y, x, cot)[0] for y in (out, ref)]
    torch.testing.assert_close(dx, expected, atol=tol, rtol=2 * tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA execution contract")
def test_grouped_frozen_map_with_inactive_reverse_columns():
    from tace.execution.fusion.quadratic.element_grouped import grouping

    # N and input width exceed the grouped dispatch threshold. Only one irrep
    # maps to the output: its transpose must zero all other feature columns.
    torch.manual_seed(42)
    layer = (
        e3nnElementLinear(
            "384x0e + 448x2e",
            "64x2e",
            bias=False,
            num_elements=7,
        )
        .cuda()
        .requires_grad_(False)
    )
    layer.__class__ = TaceLElementLinear
    layer.prepare_plan()
    z = torch.randint(7, (529,), device="cuda")
    x = torch.randn(529, layer.irreps_in.dim, device="cuda", requires_grad=True)
    cot = torch.randn(529, layer.irreps_out.dim, device="cuda")

    def evaluate(groups):
        y = layer(x, z, groups)
        return y, torch.autograd.grad(y, x, cot)[0]

    baseline = evaluate(None)
    for a, b in zip(evaluate(grouping(z, 7)), baseline, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="TACE execution CUDA schedule"
)
def test_cached_checkpoint_registration_and_flags():
    path = Path.home() / ".cache" / "tace" / "TACE-OAM-L.pt"
    if not path.is_file():
        pytest.skip("no locally cached foundation checkpoint")
    from tace import load_tace

    ref = load_tace(
        path, device="cuda", dtype="float32", target_property=["energy", "forces"]
    ).eval()
    opt = optimize_tace_l(ref, memory_mode="recompute")
    assert not opt.training and opt.get_target_property() == ref.get_target_property()
    assert opt.state_dict().keys() == ref.state_dict().keys()
    assert all(a is b for a, b in zip(opt.parameters(), ref.parameters(), strict=True))
    assert opt.readout_fn is not ref.readout_fn
    assert opt.readout_fn.representation.memory_mode == "recompute"
    assert optimize_tace_l(opt, memory_mode="recompute") is opt
    fast = optimize_tace_l(
        opt, fused_geometry=True, fused_projection=True, grouped_coefficients=True
    )
    assert fast.readout_fn.representation.grouped_coefficients
    assert not opt.readout_fn.representation.grouped_coefficients
    with pytest.raises(ValueError, match="fused_projection"):
        optimize_tace_l(ref, memory_mode="recompute", fused_projection=True)


def test_plain_element_lookups_checks_only_the_folded_tables(monkeypatch):
    from tace.execution.fusion.matching import plain_element_lookups
    from tace.models.spherical.edge import Element2EdgeUpdate
    from tace.models.spherical.node import ElementNodeEmbedding

    node = ElementNodeEmbedding(3, 4)
    edge = Element2EdgeUpdate(0, 1, 3, 2, 4, 4)
    rep = SimpleNamespace(
        node_embedding=node,
        edge_updates=[edge],
        edge_embedding=torch.nn.Embedding(3, 4, padding_idx=0),
    )
    assert plain_element_lookups(rep)
    with monkeypatch.context() as m:
        m.setattr(rep, "node_embedding", ElementNodeEmbedding(3, 4, 2))
        assert not plain_element_lookups(rep)
    for table in (node.element, edge.source_embedding, edge.target_embedding):
        for field, value in (
            ("padding_idx", 0),
            ("max_norm", 1.0),
            ("scale_grad_by_freq", True),
            ("sparse", True),
        ):
            with monkeypatch.context() as m:
                m.setattr(table, field, value)
                assert not plain_element_lookups(rep)
        with table.register_forward_hook(lambda *args: None):
            assert not plain_element_lookups(rep)


@pytest.mark.parametrize(
    ("checkpoint", "schedule", "table_name"),
    [
        ("TACE-OAM-7M", "tace_7m", "node_embedding.element"),
        ("TACE-OAM-L", "tace_l", "edge_updates.2.source_embedding"),
        ("TECE-OAM-RRA-1.0", "tece_rra", "edge_updates.1.target_embedding"),
    ],
)
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="TACE execution CUDA training"
)
def test_release_training_preserves_padding_gradient(
    monkeypatch, checkpoint, schedule, table_name
):
    from importlib import import_module

    from ase.build import bulk

    from tace import load_tace
    from tace.dataset.graph import GraphBatch, from_atoms
    from tace.dataset.quantity import KeySpecification
    from tace.execution.fusion.rotary.radial import (
        RRARepresentation,
    )
    from tace.execution.planner import optimize_model as optimize
    from tace.execution.planner import plan
    from tace.execution.released.tece_rra import RRAInteraction

    path = Path.home() / ".cache" / "tace" / f"{checkpoint}.pt"
    if not path.is_file():
        pytest.skip("no locally cached foundation checkpoint")
    if schedule == "tace_l":
        from tace.utils.env import EQX_KERNELS

        # Leave a product to lower after padding rules out the whole-model plan.
        monkeypatch.setitem(EQX_KERNELS, "product", False)
    native = load_tace(
        path, device="cuda", dtype="float32", target_property=["energy"]
    ).train()
    rep = native.readout_fn.representation
    assert plan(native, task="training").schedule == schedule
    if schedule == "tece_rra":
        assert RRARepresentation.supports(rep)
    table = rep.get_submodule(table_name)
    atoms = bulk("Fe", "bcc", a=2.86, cubic=True)
    atoms.numbers[1] = 28
    element = native.get_torch_element()
    pad, other = element.z2idx(torch.tensor([26, 28])).tolist()
    table.padding_idx = pad
    data = from_atoms(
        element,
        atoms,
        native.get_cutoff(),
        KeySpecification(),
        ["energy"],
        native.get_embedding_property(),
        training=False,
        neighborlist_backend="ase",
    )
    batch = GraphBatch.from_graphs([data]).to("cuda").copy()

    if schedule != "tece_rra":
        assert plan(native, task="training").schedule == "regional"
        with pytest.raises(ValueError, match="embedding"):
            import_module(f"tace.execution.released.{schedule}").optimize(native)
    else:
        # The rotary interaction lowering still calls these embeddings on the
        # host. Only the optional joint radial-head schedule has to stand down.
        assert plan(native, task="training").schedule == schedule
        assert not RRARepresentation.supports(rep)
    fast = optimize(native, task="training")
    optimized_rep = fast.readout_fn.representation
    if schedule == "tece_rra":
        assert not isinstance(optimized_rep, RRARepresentation)
        assert all(
            isinstance(i, RRAInteraction) for i in optimized_rep.interactions[1::2]
        )
    assert optimized_rep.get_submodule(table_name).weight is table.weight

    def evaluate(model):
        energy = model(dict(batch))["energy"].sum()
        return energy.detach(), torch.autograd.grad(energy, table.weight)[0]

    energy, grad = evaluate(native)
    actual, actual_grad = evaluate(fast)
    torch.testing.assert_close(actual, energy, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual_grad, grad, rtol=2e-4, atol=1e-5)
    assert grad[other].norm() > 0
    assert grad[pad].count_nonzero() == actual_grad[pad].count_nonzero() == 0


@pytest.mark.parametrize("frozen", [True, False])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_conditioned_radial(device, frozen):
    torch.manual_seed(127)
    dtype = torch.float32 if device == "cuda" else torch.float64
    layers = (
        torch.nn.ModuleList(
            [
                MLPV1([192, 128, 384], layer_norm=True, bias=True),
                MLPV1([192, 64, 1], layer_norm=True, bias=True),
                torch.nn.Embedding(89, 64),
                torch.nn.Embedding(89, 64),
            ]
        )
        .to(device=device, dtype=dtype)
        .requires_grad_(not frozen)
    )
    info, dens, target, source = layers
    inter = SimpleNamespace(
        edge_info=info, scatter_norm=SimpleNamespace(edge_density=dens)
    )
    update = SimpleNamespace(target_embedding=target, source_embedding=source)
    E, N = 83, 14
    edge = torch.randint(0, N, (2, E), device=device)
    species = torch.randint(0, 89, (N,), device=device)
    x = torch.randn(E, 64, dtype=dtype, device=device, requires_grad=True)
    dy = torch.randn(E, 384, dtype=dtype, device=device)
    dd = torch.randn(E, 1, dtype=dtype, device=device)
    dx = torch.randn_like(x)
    args = [x] if frozen else [x, *layers.parameters()]
    tol = (
        dict(atol=6e-5, rtol=8e-5) if device == "cuda" else dict(atol=1e-10, rtol=1e-10)
    )

    def actual():
        h, w, b, d = layer_radial(inter, update, x, species, edge)
        return project(h, w, b), d

    def aligned():
        p = prepare_radial(inter, update)
        h, w, d = affine_heads(p, x, species[edge[0]], species[edge[1]])
        assert h.shape == (E, 136)
        return h @ w, d

    def reference():
        features = ((x, None), (target(species), edge[1]), (source(species), edge[0]))
        return info(features), dens(features).square().tanh()

    def first(order, f):
        y = f()
        g = torch.autograd.grad(y, args, (dy, dd), create_graph=order == 2)
        return y, g

    if device == "cuda" and frozen:
        from tace.execution.fusion.quadratic.radial import _torch_heads
        from tace.execution.fusion.quadratic.tangent_kernels import heads

        params = prepare_radial(inter, update)
        st, tt = species[edge[0]], species[edge[1]]
        values, tangents = torch.func.jvp(
            lambda features: _torch_heads(params, features, st, tt), (x,), (dx,)
        )
        result = heads(params, x.detach(), dx, st, tt)
        for a, b in zip(result, (*values, *tangents), strict=True):
            torch.testing.assert_close(a, b, **tol)

    for order in (1, 2):
        ref, grad = first(order, reference)
        for fn in (actual, aligned):
            val, pred = first(order, fn)
            for a, b in zip((*val, *pred), (*ref, *grad), strict=True):
                torch.testing.assert_close(a, b, **tol)
        if order == 2:
            # Also test a force loss: mixed parameter/geometry derivatives.
            g2 = torch.autograd.grad((grad[0] * dx).sum(), args, materialize_grads=True)
            p2 = torch.autograd.grad((pred[0] * dx).sum(), args, materialize_grads=True)
            for a, b in zip(p2, g2, strict=True):
                if a is None or b is None:
                    assert a is b
                else:
                    torch.testing.assert_close(a, b, **tol)

    # Simulate a parameter update and a new geometry without rebuilding either MLP.
    with torch.no_grad():
        target.weight.mul_(0.8)
        x.add_(0.07)
    for a, b in zip(actual(), reference(), strict=True):
        torch.testing.assert_close(a, b, **tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA geometry kernel")
@pytest.mark.parametrize("cutoff_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("model_dtype", [torch.float32, torch.float64])
def test_y5_geometry_derivatives(cutoff_dtype, model_dtype):
    torch.manual_seed(287)
    device = "cuda"
    v = torch.randn((257, 3), device=device, dtype=torch.float64)
    v[:3] = torch.eye(3, device=device, dtype=torch.float64)
    v[3] = 0
    v[4] = torch.tensor([1e-14, -1e-14, 0.0], device=device)
    v.requires_grad_()
    # Use independent lengths for the singular points as well as physical,
    # position-dependent lengths and cutoff for the other edges.
    length = torch.cat((v[:5, :1] * 0 + 1e-14, v[5:].norm(dim=-1, keepdim=True)), 0)
    length = torch.cat((v[:3].norm(dim=-1, keepdim=True), length[3:]), 0)
    cutoff = (0.5 + torch.sigmoid(length)).to(cutoff_dtype)
    g = torch.randn((257, 36), device=device, dtype=model_dtype, requires_grad=True)
    tangent = torch.randn_like(v)

    def evaluate(native, create_graph):
        d = v / length.clamp_min(1e-12)
        y = (
            edge_attributes(v, length, cutoff, model_dtype)
            if native
            else o3.spherical_harmonics(list(range(6)), d, False, "component").to(
                model_dtype
            )
            * cutoff.to(model_dtype)
        )
        (grad,) = torch.autograd.grad(
            y, v, g, create_graph=create_graph, retain_graph=True
        )
        if create_graph:
            hv, dg = torch.autograd.grad(grad, (v, g), tangent, retain_graph=True)
            return y, grad, hv, dg
        return y, grad

    for higher in (False, True):
        for a, b in zip(evaluate(True, higher), evaluate(False, higher)):
            torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(
        edge_attributes(v, length, None, model_dtype),
        o3.spherical_harmonics(
            list(range(6)), v / length.clamp_min(1e-12), False, "component"
        ).to(model_dtype),
    )
    # Go beyond the fused mixed derivative on a regular geometry.
    u = v.detach()[5:10].requires_grad_()
    r = u.norm(dim=-1, keepdim=True)
    c = r.sigmoid().to(cutoff_dtype)
    reference = o3.spherical_harmonics(list(range(6)), u / r, False, "component").to(
        model_dtype
    ) * c.to(model_dtype)
    thirds = []
    for y in (reference, edge_attributes(u, r, c, model_dtype)):
        dy = torch.autograd.grad(y, u, g[5:10], create_graph=True)[0]
        ddy = torch.autograd.grad(dy, u, tangent[5:10], create_graph=True)[0]
        thirds.append(torch.autograd.grad(ddy, u, tangent[5:10], retain_graph=True)[0])
    torch.testing.assert_close(*thirds, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("node_grad", [True, False])
@pytest.mark.parametrize("channels,hidden,lmax", [(64, 128, 5), (128, 64, 3)])
def test_released_convolution_widths(node_grad, channels, hidden, lmax):
    torch.manual_seed(983)
    sh = o3.Irreps.spherical_harmonics(lmax)
    spec = o3.TensorProduct(
        [(channels, o3.Irrep("0e"))],
        sh,
        [(channels, ir) for _, ir in sh],
        [(0, j, j, "uvu", True) for j in range(len(sh))],
        shared_weights=False,
        internal_weights=False,
    )
    conv = O3TensorProductConv(spec, backend="cuda").cuda()
    x = torch.randn(12, channels, device="cuda", requires_grad=node_grad)
    idx = torch.randint(0, 12, (2, 37), device="cuda")
    h = torch.randn(37, hidden, device="cuda", requires_grad=True)
    a = torch.randn(37, sh.dim, device="cuda", requires_grad=True)
    w = torch.randn(hidden, spec.weight_numel, device="cuda") / hidden**0.5
    b = torch.randn(spec.weight_numel, device="cuda")
    cot = torch.randn(12, conv.output_dim, device="cuda")
    tangent = torch.randn_like(h)
    args = (a, h, x) if node_grad else (a, h)
    if node_grad:
        from equivariantx.utils.metadata import compact_metadata
        from tace.execution.fusion.quadratic.tangent_kernels import (
            coordinate_adjoint,
        )

        rows = torch.addmm(b, h, w).detach().requires_grad_()
        path_tangent = tangent @ w
        z = conv(x, a, rows, rows[:0], idx, num_nodes=12)
        gx, gy, gw = torch.autograd.grad(z, (x, a, rows), cot)
        dx, dy, dr = torch.zeros_like(x), torch.zeros_like(a), h.new_zeros(len(a), 1)
        coordinate_adjoint(
            compact_metadata(conv.kernel_metadata),
            *idx,
            x,
            a,
            rows,
            cot,
            dx,
            dy,
            dr,
            path_tangent,
        )
        for actual, expected in zip(
            (dx, dy, dr),
            (gx, gy, (gw * path_tangent).sum(-1, keepdim=True)),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, rtol=6e-5, atol=5e-5)
    for higher in (False, True):
        vals = []
        for fused in (False, True):
            if fused:
                z = bias_convolution(conv, x, a, h, w, b, idx, 12)
            else:
                z = conv(
                    x,
                    a,
                    torch.addmm(b, h, w),
                    w.new_empty(0, spec.weight_numel),
                    idx,
                    num_nodes=12,
                )
            dg = torch.autograd.grad(z, args, cot, create_graph=higher)
            hv = (torch.autograd.grad(dg[1], a, tangent)[0],) if higher else ()
            vals.append((z, *dg, *hv))
        for actual, expected in zip(vals[1], vals[0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=5e-5, atol=2e-5)


def _batch():
    return dict(
        positions=torch.tensor([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], dtype=torch.float64),
        ptr=torch.tensor([0, 2]),
        batch=torch.zeros(2, dtype=torch.long),
        atomic_numbers=torch.tensor([32, 52]),
        fidelity_idx=torch.tensor([0]),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        edge_shifts=torch.zeros(2, 3, dtype=torch.long),
        lattice=torch.eye(3, dtype=torch.float64).unsqueeze(0) * 4,
        pbc=torch.ones(1, 3, dtype=torch.bool),
        energy=torch.tensor([2.1], dtype=torch.float64),
        forces=torch.arange(6, dtype=torch.float64).reshape(2, 3),
        stress=torch.eye(3, dtype=torch.float64).unsqueeze(0),
    )


@pytest.mark.parametrize("stress", (True, False))
def test_oam_l_bucket_is_disconnected_and_ignores_padding_in_loss(stress):
    data = _batch()
    packed = _pack(data, 4, 9, 1, stress)
    assert packed["ptr"].tolist() == [0, 2, 5]
    torch.testing.assert_close(packed["edge_index"][:, :2], data["edge_index"])
    src, dst = packed["edge_index"][:, 2:]
    assert src.min() >= 2 and src.max() < 5
    torch.testing.assert_close(src, dst)
    r = packed["edge_shifts"][2:].double() @ packed["lattice"][-1]
    assert (r.norm(dim=1) > 6.0).all()
    theta = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    pred = dict(
        energy=packed["energy"] * theta + 0.1, forces=packed["positions"] * theta
    )
    if stress:
        pred["stress"] = packed["lattice"] * theta
    val = _efs_loss(pred, packed)
    ref = ((pred["energy"][:1] - data["energy"]) / 2).square().mean()
    ref = ref + (pred["forces"][:2] - data["forces"]).square().mean()
    if stress:
        ref = ref + (pred["stress"][:1] - data["stress"]).square().mean()
    from tace.training.loss import WeightedSumLoss

    targets = ["energy", "forces"] + (["stress"] if stress else [])
    names = ["mse_per_atom_energy", "mse_forces"] + (["mse_stress"] if stress else [])
    normal = WeightedSumLoss([{"type": name} for name in names])
    normalized = normal(pred, _pack(data, 4, 9, 1, stress, joint=True))
    torch.testing.assert_close(normalized, ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(val, ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(val, theta, retain_graph=True)[0],
        torch.autograd.grad(ref, theta)[0],
        atol=1e-12,
        rtol=1e-12,
    )


def test_oam_l_bucket_rejects_missing_labels_and_overflow():
    data = _batch()
    with pytest.raises(ValueError, match="bucket"):
        _pack(data, 1, 9, 1, True)
    data["forces_weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unit forces_weight"):
        _pack(data, 4, 9, 1, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="regional CUDA Graph replay")
@pytest.mark.parametrize("all_atoms,scale_zbl", [(False, True), (True, False)])
@pytest.mark.parametrize("zbl_cutoff", [None, "c2taylor", "c3taylor"])
def test_regional_bucket_scale_shift_and_zbl_boundaries(
    monkeypatch, all_atoms, scale_zbl, zbl_cutoff
):
    from copy import deepcopy

    from tace.execution.planner import optimize_model as optimize
    from tace.execution.training import buckets as training
    from tace.models.adapter import TensorModel
    from tace.models.spherical.tace import SphericalTACE
    from tace.utils.env import ACCELERATION_ENV
    from tests.execution.test_tace_plan import make_model

    for flag in ACCELERATION_ENV.values():
        monkeypatch.setenv(flag, "0")
    torch.manual_seed(73)
    torch.set_default_dtype(torch.float32)
    cfg = deepcopy(make_model().readout_fn.model_config)
    cfg["statistics"][0].update(rms_forces={1: 0.8, 8: 1.3}, shift={1: -0.2, 8: 0.4})
    cfg["scale_shift"].update(
        enable=True,
        all_atoms=all_atoms,
        scale_zbl=scale_zbl,
        scale_type="rms_forces",
        shift_type="shift",
        scale_trainable=True,
        shift_trainable=True,
    )
    cfg["short_range"]["zbl"].update(
        enable=True,
        trainable=True,
        cutoff_fn=zbl_cutoff,
        type="lammps",
    )
    cfg["special"]["covalent_radii"] = {"type": "pyykko", "scale": 1.1}
    native, host = (
        TensorModel(SphericalTACE(**deepcopy(cfg))).cuda().train() for _ in range(2)
    )
    host.load_state_dict(native.state_dict())
    fast = optimize(host, task="training", backend="cuda")
    assert training.supports_training_buckets(fast)
    opt, ref_opt = (torch.optim.SGD(m.parameters(), lr=1e-5) for m in (host, native))
    assert all(
        p is q for p, q in zip(host.parameters(), fast.parameters(), strict=True)
    )
    live_terms = (
        *fast.readout_fn.scale_shift.parameters(),
        *fast.readout_fn.zbl.parameters(),
    )
    before = [p.detach().clone() for p in live_terms]
    for bad in ("scale_shift", "zbl"):
        with monkeypatch.context() as patch:
            patch.setitem(fast.readout_fn._modules, bad, torch.nn.Identity())
            assert not training.supports_training_buckets(fast)
    with monkeypatch.context() as patch:
        patch.setattr(fast.readout_fn.zbl, "cutoff_fn", lambda x, *a: x.mean())
        assert not training.supports_training_buckets(fast)
    with monkeypatch.context() as patch:
        patch.setitem(
            fast.readout_fn.energy_readouts._modules, "0", torch.nn.Identity()
        )
        assert not training.supports_training_buckets(fast)

    def structure(kind):
        # Exactly one real structure per minibatch. This distinguishes globally
        # empty topology from a single atom with actual periodic self images.
        n = 2 if kind == "dimer" else 1
        xyz = torch.tensor(
            [[0, 0, 0], [0.67, 0.12, -0.03]], device="cuda", dtype=torch.float64
        )[:n]
        idx = torch.tensor([[0, 1], [1, 0]], device="cuda")
        shift = idx.new_zeros((2, 3))
        if kind == "isolated":
            idx, shift = idx[:, :0].contiguous(), shift[:0]
        elif kind == "periodic":
            idx.zero_()
            shift[:, 0] = shift.new_tensor([-1, 1])
        cell = torch.diag(xyz.new_tensor([1.05, 3.0, 3.3]))[None]
        return dict(
            positions=xyz,
            edge_index=idx,
            edge_shifts=shift,
            lattice=cell,
            pbc=torch.full((1, 3), kind == "periodic", dtype=torch.bool, device="cuda"),
            ptr=idx.new_tensor([0, n]),
            batch=idx.new_zeros(n),
            node_type=idx.new_tensor([1, 0])[:n],
            fidelity_idx=idx.new_zeros(1),
            energy=xyz.new_tensor([0.12]),
            forces=xyz.new_full((n, 3), 0.03),
            stress=0.02 * cell,
        )

    batches = [structure(k) for k in ("isolated", "periodic", "dimer")]

    # A short dummy periodic image activates ZBL even while the only real
    # structure has zero edges. Its trainable coefficient gradients must vanish.
    def active(dummy, *a, **kw):
        packed = _pack(dummy, *a, **kw)
        packed["lattice"][-1] = torch.diag(
            packed["lattice"].new_tensor([0.4, 0.3, 0.4])
        )
        packed["energy"][-1] = 100
        return packed

    monkeypatch.setattr(training, "_pack", active)
    replay = training.BucketedEFSTrainingStep(
        fast, opt, batches[0], max_atoms=2, max_edges=2
    )
    graph = replay.step.graph
    for i, batch in enumerate(batches):
        ref_opt.zero_grad(set_to_none=True)
        y = native(dict(batch))
        # Sensitivity to the trainable shift is exactly one unless the legacy
        # isolated-atom rule suppresses it. Both atoms of the dimer are real.
        ds = torch.autograd.grad(
            y["energy"].sum(), native.readout_fn.scale_shift.shift, retain_graph=True
        )[0]
        assert ds.sum().item() == (
            0 if i == 0 and not all_atoms else len(batch["positions"])
        )
        if i == 1:
            assert y["stress"].abs().max() > 0
        if i == 2:
            assert y["forces"].abs().max() > 0
        loss = (((y["energy"] - batch["energy"]) / batch["ptr"].diff()) ** 2).mean()
        for k in ("forces", "stress"):
            loss = loss + (y[k] - batch[k]).square().mean()
        loss.backward()
        ref_opt.step()
        got = replay(batch)
        assert replay.step.graph is graph
        for k in ("energy", "forces", "stress", "loss"):
            torch.testing.assert_close(
                got[k], loss if k == "loss" else y[k], atol=3e-5, rtol=4e-4
            )
        for (key, p), (other, q) in zip(
            fast.named_parameters(), native.named_parameters(), strict=True
        ):
            assert key == other and (p.grad is None) == (q.grad is None)
            torch.testing.assert_close(p.grad, q.grad, atol=3e-5, rtol=4e-4, msg=key)
            torch.testing.assert_close(p, q, atol=2e-6, rtol=3e-5, msg=key)
        for p in fast.readout_fn.zbl.parameters():
            assert (p.grad.abs().max() > 0).item() == (i != 0)
    assert all(
        not torch.equal(p, old) for p, old in zip(live_terms, before, strict=True)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture")
@pytest.mark.parametrize("failure", [None, "warmup", "deferred_record"])
def test_fixed_shape_capture_preserves_caller_gradients(failure, monkeypatch):
    from tace.execution.training.buckets import FixedShapeTrainingStep

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, device="cuda"))
            self.bias = torch.nn.Parameter(torch.zeros(2, device="cuda"))

        def prepare_property_data(self, batch):
            return batch

        def forward(self, data):
            return {"energy": self.weight * data["x"] + self.bias}

    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    # A host-owned optimizer may do more than set .grad = None. Warmup,
    # deferred recording and replay must never trigger its override.
    monkeypatch.setattr(
        optimizer, "zero_grad", lambda *a, **kw: pytest.fail("called host zero_grad")
    )
    batch = {"x": torch.tensor([2.0, 3.0], device="cuda")}
    caller = model.weight.grad = torch.full((4,), 7.0, device="cuda")[::2]
    calls = 0

    def loss(outputs, data):
        nonlocal calls
        calls += 1
        if (failure, calls) in (("warmup", 2), ("deferred_record", 3)):
            raise RuntimeError("injected objective failure")
        return outputs["energy"].sum()

    def build(**kwargs):
        return FixedShapeTrainingStep(
            model, optimizer, batch, loss, ["energy"], **kwargs
        )

    if failure == "warmup":
        with pytest.raises(RuntimeError, match="injected objective failure"):
            build()
    elif failure == "deferred_record":
        recordings = []
        build(_recordings=recordings)
        assert model.weight.grad is caller and model.bias.grad is None
        # prepare_all may warm several buckets before invoking this closure.
        caller = model.weight.grad = caller.clone()
        with pytest.raises(RuntimeError, match="injected objective failure"):
            recordings[0]()
    else:
        step = build()
    assert model.weight.grad is caller and model.bias.grad is None
    torch.testing.assert_close(caller, torch.full_like(caller, 7.0))
    if failure is None:
        step.replay_outputs(batch)
        assert model.weight.grad is caller and model.bias.grad is None
        torch.testing.assert_close(step.gradients[0], batch["x"])
        torch.testing.assert_close(caller, torch.full_like(caller, 7.0))
        step.replay({"x": batch["x"] + 1})
        assert model.weight.grad is not caller
        torch.testing.assert_close(model.weight.grad, batch["x"] + 1)
        torch.testing.assert_close(model.bias.grad, torch.ones_like(model.bias))


def test_replay_bindings_track_aliased_modules_and_storage(monkeypatch):
    from tace.execution.training.replay_loss import _Bindings

    class Model(torch.nn.Module):
        def get_target_property(self):
            return self.targets

        def get_embedding_property(self):
            return []

    m = Model()
    m.left = m.right = torch.nn.Linear(3, 3)
    m.targets, m.flags = ["energy"], SimpleNamespace(forces=False)
    m.register_buffer("scale", torch.ones(3))
    p = m.left.weight
    m.right.register_parameter("alias", p)
    state = _Bindings(m)
    with torch.no_grad():
        p.add_(1)  # Normal optimizer/EMA writes do not invalidate capture.
    assert state.matches(m.eval().train())
    with monkeypatch.context() as patch:
        patch.setitem(m._modules, "right", torch.nn.Linear(3, 3))
        assert not state.matches(m)
    with monkeypatch.context() as patch:
        patch.setitem(m.left._parameters, "alias", m.left.bias)
        assert not state.matches(m)
    with p.register_hook(lambda g: g):
        assert not state.matches(m)
    with p.register_post_accumulate_grad_hook(lambda _: None):
        assert not state.matches(m)
    p.requires_grad_(False)
    assert not state.matches(m)
    p.requires_grad_(True)
    with m.left.register_forward_pre_hook(lambda *args: None):
        assert not state.matches(m)
    original = p.detach()
    for change in (
        original.T,
        original.clone(),
    ):  # same ptr, different stride / new ptr
        p.data = change
        assert not state.matches(m)
    p.data = original
    assert state.matches(m)
    with monkeypatch.context() as patch:
        patch.setattr(m.flags, "forces", True)
        assert not state.matches(m)
    m.scale.add_(1)  # Same layout and address, new buffer version.
    assert not state.matches(m)


def test_bucketed_loss_rejects_cross_node_head_and_tracks_objective():
    from omegaconf import OmegaConf

    from tace.execution.training.replay_loss import (
        _local_readout,
        _loss_signature,
    )
    from tace.models.spherical.readout import ScalarReadout
    from tace.training.loss import WeightedSumLoss

    head = ScalarReadout(0, 1, [4], False, 2, 1, True, "4x0e", "1x0e")
    from equivariantx.o3 import Linear

    assert _local_readout(head, Linear)
    head.acts[0] = torch.nn.Softmax(dim=0)
    assert not _local_readout(head, Linear)
    glu = ScalarReadout(0, 1, [4], False, 2, 1, True, "4x0e", "1x0e", "glu")
    assert _local_readout(glu, Linear)
    obj = WeightedSumLoss(
        [
            {"type": "mse_energy"},
            {"type": "mae_forces", "weight": 2.0, "element_weights": [0.5, 0.8]},
            {"type": "mae_voigt_stress", "weight": 3.0},
        ],
    )
    weights = OmegaConf.create([0.5, 0.8])
    before = _loss_signature(obj)
    obj.terms[1].options["element_weights"] = weights
    assert _loss_signature(obj) == before
    weights[0] = 0.9
    assert _loss_signature(obj) != before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph E/F/S training")
def test_release_bucketed_loss_delayed_backward_and_binding():
    from tace import load_tace
    from tace.execution.planner import optimize_model as optimize
    from tace.execution.training.replay_loss import BucketedTrainingLoss
    from tace.training.loss import WeightedSumLoss

    path = Path.home() / ".cache" / "tace" / "TACE-OAM-7M.pt"
    if not path.is_file():
        pytest.skip("no cached TACE-7M checkpoint")
    targets = ["energy", "forces", "stress"]
    native = load_tace(
        path, device="cuda", dtype="float32", target_property=targets
    ).train()
    model = optimize(
        load_tace(
            path, device="cuda", dtype="float32", target_property=targets
        ).train(),
        task="training",
    )
    params = tuple(p for p in model.parameters() if p.requires_grad)
    ref = tuple(p for p in native.parameters() if p.requires_grad)
    opt = torch.optim.SGD(params, lr=1e-4)
    objective = WeightedSumLoss(
        [
            {"type": "mse_per_atom_energy", "weight": 0.6},
            {"type": "mae_forces", "weight": 0.4, "element_weights": [0.8] * 89},
            {"type": "mae_voigt_stress", "weight": 0.2},
        ],
    )
    with (
        params[0].register_hook(lambda g: g * 2),
        pytest.raises(ValueError, match="whole training plan"),
    ):
        BucketedTrainingLoss(model, opt, objective, (4, 4))
    bucket = BucketedTrainingLoss(model, opt, objective, (4, 4))
    a = {k: v.cuda() for k, v in _batch().items()}
    a.update(
        {
            k: a["energy"].new_ones(1)
            for k in ("entropy", "energy_weight", "forces_weight", "stress_weight")
        }
    )
    a["node_type"] = model.prepare_property_data(a)["node_type"]
    b = dict(
        a,
        positions=a["positions"] * 1.23,
        forces=a["forces"] + 0.7,
        stress_weight=a["stress_weight"] * 0,
    )
    expected = []
    gradients = []
    for batch in (a, b):
        pred = native(batch)
        loss = objective(pred, batch)
        gradients.append(torch.autograd.grad(loss, ref, allow_unused=True))
        expected.append(({k: pred[k].detach() for k in targets}, loss.detach()))
    caller = params[0].grad = torch.ones_like(params[0])
    first = bucket(a, objective)
    second = bucket(b, objective)
    assert bucket.captures == 1 and bucket.replays == 2
    assert params[0].grad is caller and all(p.grad is None for p in params[1:])
    for (pred, loss), (ref, ref_loss) in zip((first, second), expected, strict=True):
        torch.testing.assert_close(pred, ref, atol=4e-4, rtol=3e-4)
        torch.testing.assert_close(loss, ref_loss, atol=4e-4, rtol=3e-4)
    (first[1] / 2).backward()
    (second[1] / 2).backward()
    del first, second, loss
    for i, (p, da, db) in enumerate(zip(params, *gradients, strict=True)):
        if da is None:
            assert db is p.grad is None
        else:
            torch.testing.assert_close(
                p.grad, (da + db) / 2 + int(i == 0), atol=3e-3, rtol=3e-3
            )
    with pytest.raises(ValueError, match="bucket"):
        bucket(
            dict(
                a,
                edge_index=a["edge_index"].repeat(1, 3),
                edge_shifts=a["edge_shifts"].repeat(3, 1),
            ),
            objective,
        )
    with (
        model.readout_fn.energy_readouts.register_forward_hook(lambda *args: None),
        pytest.raises(ValueError, match="changed"),
    ):
        bucket(a, objective)
    old = model.readout_fn.cutoff
    model.readout_fn.cutoff = old.clone()
    with pytest.raises(ValueError, match="changed"):
        bucket(a, objective)
    model.readout_fn.cutoff = old
    objective.terms[0].weight *= 1.5
    objective.terms[1].options["element_weights"][a["node_type"][0].item()] = 0.5
    assert bucket(a, objective)[1].item() == pytest.approx(
        objective(native(a), a).item(), rel=3e-4, abs=4e-4
    )
    assert bucket.captures == 2
    pair = {
        k: torch.cat((v, v))
        for k, v in a.items()
        if k not in ("ptr", "batch", "edge_index")
    }
    pair.update(
        ptr=a["ptr"].new_tensor([0, 2, 4]),
        batch=torch.cat((a["batch"], a["batch"] + 1)),
        edge_index=torch.cat((a["edge_index"], a["edge_index"] + 2), dim=1),
    )
    assert bucket(pair, objective)[1].item() == pytest.approx(
        objective(native(pair), pair).item(), rel=3e-4, abs=4e-4
    )
    assert bucket.captures == 3
    bucket.clear()
    assert bucket.step is None


def test_oam_l_multibucket_reuses_graphs_and_optimizer(monkeypatch):
    from tace.execution.training import buckets as training

    weight = torch.nn.Parameter(torch.tensor(1.0))
    reference = torch.nn.Parameter(weight.detach().clone())
    optimizer = torch.optim.AdamW([weight])
    baseline = torch.optim.AdamW([reference])
    captures = []

    def update(p, opt, batch):
        opt.zero_grad(set_to_none=True)
        (p * batch["positions"].sum() - 0.3).square().backward()
        opt.step()

    def capture(p, opt, batch, *, max_atoms, max_edges, joint):
        captures.append((max_atoms, max_edges))
        return lambda b: update(p, opt, b)

    monkeypatch.setattr(training, "BucketedEFSTrainingStep", capture)
    step = training.MultiBucketEFSTrainingStep(weight, optimizer, [(3, 4), (2, 2)])
    with pytest.raises(ValueError, match="FP32/FP64 CUDA TACE-L"):
        training.MultiBucketEFSTrainingStep(
            weight, optimizer, [(2, 2)], native_product=True
        )
    a = _batch()
    b = {
        **a,
        "edge_index": torch.tensor([[0, 1, 2], [1, 2, 0]]),
        "positions": torch.ones(3, 3),
        "ptr": torch.tensor([0, 3]),
    }
    assert step.prepare_all([a, a]) is step
    for batch in (a, b, a):
        step.prepare(batch)
        step(batch)
        update(reference, baseline, batch)
        torch.testing.assert_close(weight, reference)
    assert captures == [(2, 2), (3, 4)]
    assert optimizer.state[weight]["step"].item() == 3
    with pytest.raises(ValueError, match="exceeds"):
        step({**b, "positions": torch.ones(4, 3)})
    with pytest.raises(ValueError, match="structures"):
        step({**a, "ptr": torch.tensor([0, 1, 2])})

    with pytest.raises(ValueError, match="non-joint fused AdamW"):
        training.MultiBucketEFSTrainingStep(
            weight, optimizer, [(2, 2)], share_workspace=True
        )


def test_oam_l_prepare_all_phases_and_restores_failed_buckets(monkeypatch):
    from types import SimpleNamespace

    from tace.execution.training import buckets as training

    p = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([p])
    caller_grad = p.grad = torch.ones_like(p)
    native, layer = object(), SimpleNamespace(native_square=None)
    events, failure = [], set()

    def build(model, optimizer, batch, *, max_atoms, _recordings=None, **options):
        def record():
            assert layer.native_square is native
            events.append(("record", max_atoms))
            p.grad = torch.zeros_like(p)
            if max_atoms in failure:
                raise RuntimeError("cannot record")

        assert layer.native_square is native
        events.append(("warm", max_atoms))
        p.grad = torch.zeros_like(p)
        if _recordings is None:
            record()
        else:
            _recordings.append(record)
        return lambda b: max_atoms

    monkeypatch.setattr(training, "BucketedEFSTrainingStep", build)
    step = training.MultiBucketEFSTrainingStep(p, optimizer, [(2, 2), (3, 3), (4, 4)])
    step.workspace = SimpleNamespace(
        params=(p,), check=lambda: None, publish=lambda x: x
    )
    step._native_products = ((layer, native),)
    a = _batch()
    b = {**a, "positions": torch.ones(3, 3)}
    c = {**a, "positions": torch.ones(4, 3)}
    failure.add(3)
    with pytest.raises(RuntimeError, match="cannot record"):
        step.prepare_all([a, b])
    assert step.graphs is None and not step._steps
    assert p.grad is caller_grad and layer.native_square is None
    failure.clear()
    events.clear()
    assert step.prepare_all(iter([a, a, b])) is step
    assert events == [("warm", 2), ("warm", 3), ("record", 2), ("record", 3)]
    assert p.grad is caller_grad and layer.native_square is None and not optimizer.state
    events.clear()
    assert step(a) == 2 and step(b) == 3
    assert not events
    assert step(c) == 4 and events == [("warm", 4), ("record", 4)]
    with pytest.raises(ValueError, match="exceeds"):
        step.prepare_all([a, {**b, "positions": torch.ones(7, 3)}])
    assert step(b) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph workspace")
def test_oam_l_serial_workspace_owns_outputs_and_rejects_other_streams():
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident

    from tace.execution.training.buckets import _SerialTrainingWorkspace

    p = torch.nn.Parameter(torch.ones(3, device="cuda"))
    w = object.__new__(_SerialTrainingWorkspace)
    w.params, w.gradients = (p,), [torch.empty_like(p)]
    w.thread, w.caller_stream = get_ident(), torch.cuda.current_stream()
    w.check()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(RuntimeError, match="stream"),
    ):
        w.check()
    with ThreadPoolExecutor(1) as worker, pytest.raises(RuntimeError, match="thread"):
        worker.submit(w.check).result()
    private = torch.arange(3.0, device="cuda")
    p.grad = private
    old = w.publish({"forces": private})["forces"]
    private.zero_()
    torch.testing.assert_close(old, torch.arange(3.0, device="cuda"))
    torch.testing.assert_close(p.grad, old)
    p.grad = private
    new = w.publish({"forces": private})["forces"]
    torch.testing.assert_close(p.grad, new)
    torch.testing.assert_close(old, torch.arange(3.0, device="cuda"))


@pytest.mark.parametrize("joint", [False, True])
def test_oam_l_microbatch_uses_full_efs_denominators_and_one_update(joint):
    from tace.execution.training.buckets import (
        BucketedEFSTrainingStep,
    )
    from tace.training.loss import WeightedSumLoss

    a, b = _batch(), _batch()
    for k in ("positions", "forces", "atomic_numbers", "batch"):
        b[k] = b[k][:1]
    b["ptr"] = torch.tensor([0, 1])
    b["edge_index"], b["edge_shifts"] = b["edge_index"][:, :0], b["edge_shifts"][:0]
    b["forces"] = b["forces"] + 3
    theta = torch.nn.Parameter(torch.tensor(1.3, dtype=torch.float64))
    reference = torch.nn.Parameter(theta.detach().clone())
    opt = torch.optim.AdamW([theta], lr=1e-3)
    baseline = torch.optim.AdamW([reference], lr=1e-3)

    def predictions(p, d):
        return dict(
            energy=p * d["energy"] + 0.2,
            forces=p * d["positions"],
            stress=p * d["lattice"],
        )

    predicted = [predictions(reference, d) for d in (a, b)]
    expected = sum(
        ((v["energy"] - d["energy"]) / len(d["positions"])).square().mean() / 2
        + (v["forces"] - d["forces"]).square().sum() / 9
        + (v["stress"] - d["stress"]).square().mean() / 2
        for d, v in zip((a, b), predicted, strict=True)
    )
    expected.backward()
    baseline.step()
    grad = torch.zeros_like(theta)
    normal = WeightedSumLoss(
        [
            {"type": "mse_per_atom_energy"},
            {"type": "mse_forces"},
            {"type": "mse_stress"},
        ],
    )

    def replay(d):
        with torch.enable_grad():
            out = predictions(theta, d)
            loss = normal(out, d) if joint else _efs_loss(out, d, microbatches=2)
            grad.copy_(torch.autograd.grad(loss, theta)[0])
        return {k: v.detach() for k, v in out.items()} | {"loss": loss.detach()}

    # Only CUDA capture is replaced by the CPU replay above. Keep the real
    # target signature: packing uses it to distinguish E/F/S from EFSM.
    step = object.__new__(BucketedEFSTrainingStep)
    step.targets = set(predicted[0])
    step.cap, step.microbatches = (4, 9, 1, True, joint), 2
    step.dummy_cell, step.edge_layout = None, "native"
    step.step = SimpleNamespace(replay=replay, optimizer=opt)
    step.active, step.accumulated = [(theta, grad)], [torch.empty_like(grad)]
    with pytest.raises(ValueError, match="2 structure microbatches"):
        step([a])
    out = step([a, b])
    for k in predicted[0]:
        torch.testing.assert_close(out[k], torch.cat([v[k] for v in predicted]))
    torch.testing.assert_close(out["loss"], expected)
    torch.testing.assert_close(theta.grad, reference.grad)
    torch.testing.assert_close(theta, reference)
    assert opt.state[theta]["step"].item() == 1


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="native tiled quadratic kernels"
)
def test_tiled_quadratic_value_and_adjoint(monkeypatch):
    """Exercise the same-operand transpose and a ragged final node tile."""
    from tace.execution.fusion.quadratic import product as tiled
    from tace.execution.released.tace_l import _QuadraticACE

    torch.manual_seed(303)
    inp = "3x0e + 3x1o"
    out = "3x0e + 3x1o + 3x2e"
    tp = o3.TensorProduct(
        inp,
        inp,
        out,
        [
            (0, 0, 0, "uuu", False),
            (0, 1, 1, "uuu", False),
            (1, 1, 0, "uuu", False),
            (1, 1, 2, "uuu", False),
        ],
    )
    coef = TaceLElementLinear(out, "2x0e + 2x1o + 1x2e", num_elements=4, bias=True)
    head = torch.nn.Module()
    head.tp = tp
    product = torch.nn.Module()
    product.aces = torch.nn.ModuleList([head])
    product.coefs = torch.nn.ModuleList([torch.nn.Identity(), coef])
    product.double().cuda().requires_grad_(False)
    coef.prepare_plan()
    _QuadraticACE.prepare_paths(product)
    monkeypatch.setattr(tiled, "TILE", 3)
    x = torch.randn(
        8, tp.irreps_in1.dim, dtype=torch.float64, device="cuda", requires_grad=True
    )
    z = torch.tensor([0, 1, 2, 3, 0, 3, 2, 1], device="cuda")
    cot = torch.randn(8, coef.irreps_out.dim, dtype=x.dtype, device=x.device)
    expected = e3nnElementLinear.forward(coef, tp(x, x), z)
    actual = tiled.frozen_quadratic(product, x, z)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, cot)[0],
        torch.autograd.grad(expected, x, cot)[0],
        rtol=2e-6,
        atol=2e-6,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native OAM-L square")
def test_native_layout_quadratic_value_vjp_and_hvp():
    from tace.execution.fusion.quadratic.product_kernels import (
        adjoint,
        mixed,
        square,
        square_metadata,
    )
    from tace.execution.released.tace_l import _QuadraticACE

    torch.manual_seed(404)
    inp = "64x0e + 64x1o"
    tp = o3.TensorProduct(
        inp,
        inp,
        "64x0e + 64x0e + 64x1o + 64x2e",
        [
            (0, 0, 0, "uuu", False),
            (1, 1, 1, "uuu", False),
            (0, 1, 2, "uuu", False),
            (1, 1, 3, "uuu", False),
        ],
    ).cuda()
    product = torch.nn.Module()
    head = torch.nn.Module()
    head.tp = tp
    product.aces = torch.nn.ModuleList([head])
    product.register_parameter(
        "dummy", torch.nn.Parameter(torch.empty(0, device="cuda"))
    )
    _QuadraticACE.prepare_paths(product)
    x = torch.randn(11, tp.irreps_in1.dim, device="cuda", requires_grad=True)
    meta = square_metadata(product)
    q = square(meta, x)
    ref = tp(x, x)
    dq = torch.randn_like(ref)
    torch.testing.assert_close(q, ref, rtol=4e-6, atol=3e-6)
    direct = torch.autograd.grad(q, x, dq, retain_graph=True)[0]
    vjps = [torch.autograd.grad(t, x, dq, create_graph=True)[0] for t in (q, ref)]
    for v in [direct, vjps[0]]:
        torch.testing.assert_close(v, vjps[1], rtol=4e-6, atol=3e-6)
    vector = torch.randn_like(x)
    hvps = [torch.autograd.grad(v, x, vector)[0] for v in vjps]
    torch.testing.assert_close(*hvps, rtol=2e-6, atol=2e-6)
    expected = tp(x, vector) + tp(vector, x)
    jvp_native = mixed(meta, x, vector)
    _, jvp_func = torch.func.jvp(lambda t: square(meta, t), (x,), (vector,))
    for actual in (jvp_native, jvp_func):
        torch.testing.assert_close(actual, expected, rtol=5e-6, atol=4e-6)
    _, hessian_func = torch.func.jvp(lambda t: adjoint(meta, t, dq), (x,), (vector,))
    torch.testing.assert_close(hessian_func, hvps[1], rtol=5e-6, atol=4e-6)
    _, mixed_func = torch.func.jvp(lambda t: mixed(meta, t, vector), (x,), (vector,))
    torch.testing.assert_close(mixed_func, 2 * tp(vector, vector), rtol=5e-6, atol=4e-6)
    from torch.fx.experimental.proxy_tensor import make_fx

    def force_graph(t, g):
        y = square(meta, t)
        return y, torch.autograd.grad(y, t, g)[0]

    traced = make_fx(force_graph)(x, dq)
    exported = torch.export.export(traced, (x, dq), strict=False)
    for graph in (
        traced.graph,
        exported.graph_module.graph,
        exported.run_decompositions().graph_module.graph,
    ):
        calls = {node.target for node in graph.nodes}
        assert torch.ops.eqx_oam_l_product.square.default in calls
        assert torch.ops.eqx_oam_l_product.square_vjp.default in calls


@pytest.mark.parametrize("kind", ["order", "xl"])
@pytest.mark.parametrize("before_lowering", [False, True])
def test_live_spectral_linear_lowering(kind, before_lowering):
    from copy import deepcopy

    from equivariantx import o2
    from tace.execution.fusion.cgtp.model import LinearMap, transplant
    from tace.execution.fusion.rotary.program import program_parameters
    from tace.execution.released.tece_rra import OrderLinear
    from tace.models.linear import e3nnLinear
    from tace.models.sigma_reparam import (
        enable_sigma_reparam,
        fold_sigma_reparam,
        update_sigma_reparam,
    )

    if kind == "order":
        source = o2.Linear(
            "3x0e+3x1m", "4x0e+4x1m", biases=True, backend="torch"
        ).double()
    else:
        source = e3nnLinear("3x0e+3x1o", "4x0e+4x1o").double()
    reference = enable_sigma_reparam(deepcopy(source))
    if before_lowering:
        enable_sigma_reparam(source)
    layer = OrderLinear(source) if kind == "order" else transplant(LinearMap, source)
    if not before_lowering:
        enable_sigma_reparam(layer)
    layer.sigma_reparam.load_state_dict(reference.sigma_reparam.state_dict())
    x = torch.randn(7, source.irreps_in.dim, dtype=torch.float64)
    update_sigma_reparam(layer)
    update_sigma_reparam(reference)
    torch.testing.assert_close(layer(x), reference(x))
    if kind == "order":
        host = torch.nn.Module()
        host.linear_up = layer
        names = [
            name for name, _ in host.named_parameters() if ".sigma_reparam." not in name
        ]
        operands = dict(zip(names, program_parameters(host), strict=True))
        weight = operands["linear_up.weight.0"]
        torch.testing.assert_close(weight, reference.sigma_reparam(reference.weight)[0])
        assert (
            torch.autograd.grad(
                weight.square().sum(), layer.sigma_reparam.blocks[0].gamma
            )[0].abs()
            > 0
        )
    torch.testing.assert_close(fold_sigma_reparam(deepcopy(layer))(x), reference(x))
