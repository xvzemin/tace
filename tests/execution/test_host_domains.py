"""Directed spatial domains preserve periodic images, energies and their derivatives."""

import numpy as np
import pytest
import torch

from tace.execution import host_domains
from tace.execution.host_domains import DomainTopology


@pytest.mark.parametrize("pbc", [[True] * 3, [True, True, False], [False] * 3])
def test_streamed_neighborhoods_preserve_all_hops(pbc):
    from tace.dataset.neighbors import get_neighborhood_batch

    rng = np.random.default_rng(13)
    cell = np.array([[40.0, 0, 0], [7.0, 11.0, 0], [0, 0, 2.6]])
    xyz = rng.random((120, 3)) @ cell
    xyz[0] += cell[0]
    xyz[1] = xyz[2] + [0.1, 0.0, 0.0]
    ptr = np.array([0, len(xyz)])
    index, shifts, _ = get_neighborhood_batch(xyz, ptr, 2.8, pbc, cell, device="cpu")
    full = DomainTopology(index, shifts, ptr)
    local = host_domains.LocalTopology(xyz, cell[None], np.array([pbc]), ptr, 2.8)
    groups = list(local.centers(0, 13))
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(xyz)))
    for core in groups:
        nodes, edges, images, owned = local.domain(core, 0, 3, "cpu")
        ref, rows, offsets, _ = full.domain(core, 0, 3)
        np.testing.assert_array_equal(nodes[owned], core)

        def pairs(ids, row, shift):
            return sorted(map(tuple, np.column_stack((ids[row].T, shift))))

        assert pairs(nodes, edges, images) == pairs(ref, rows, offsets)


def test_local_verlet_reuses_candidates_and_reselects_active_edges():
    xyz = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.9, 0.0, 0.0]])
    blocks = {}
    for x, expected in ((1.1, set()), (0.95, {(0, 1), (1, 2)})):
        xyz[1, 0] = x
        local = host_domains.LocalTopology(
            xyz,
            np.eye(3)[None] * 5,
            np.zeros((1, 3), bool),
            [0, 3],
            1.0,
            skin=0.6,
            previous=blocks,
        )
        nodes, edges, _, _ = local.domain(np.array([0]), 0, 2, "cpu")
        assert set(map(tuple, np.sort(nodes[edges].T, axis=1))) == expected
        search = next(iter(local.blocks.values()))
        assert search.verlet.reference[1, 0] == 1.1
        blocks = local.blocks


def test_file_rows_are_stable_across_input_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(host_domains, "EDGE_BLOCK", 2)
    index = np.array([[3, 1, 0, 1, 1, 2, 3, 0], [4, 0, 1, 0, 2, 1, 3, 0]])
    shifts = np.array([[k, 0, 0] for k in (0, -129, 1, 7, 2, 0, 255, 1)])
    ptr = [0, 3, 5, 6]
    store = tmp_path / "graph"
    DomainTopology(index, shifts, ptr, directory=store)
    top = DomainTopology.open(store)
    order = index[1].argsort(kind="stable")
    assert isinstance(top.shifts, np.memmap) and top.shifts.dtype == np.int16
    np.testing.assert_array_equal(top.sources, index[0, order])
    np.testing.assert_array_equal(top.shifts, shifts[order])
    nodes, edges, images, owned = top.domain(np.array([4]), 1, 1)
    np.testing.assert_array_equal(nodes[edges], [[3], [4]])
    np.testing.assert_array_equal(nodes[owned], [4])
    np.testing.assert_array_equal(images, [[0, 0, 0]])
    assert top.domain(np.array([5]), 2, 3)[1].shape == (2, 0)
    for lo, hi in ((0, 3), (3, 6), (5, 6), (0, 6)):
        local, images = top.contiguous_edges(lo, hi)
        rows = order[(index[1, order] >= lo) & (index[1, order] < hi)]
        np.testing.assert_array_equal(local + lo, index[:, rows])
        np.testing.assert_array_equal(images, shifts[rows])
    assert list(top.graph_ranges(2, 20, 20)) == [(0, 1), (1, 3)]
    assert list(top.graph_ranges(1, 3, 3)) == [(0, 1), (1, 3)]
    assert list(top.graph_ranges(1, 2, 20)) == [(0, 1), (1, 2), (2, 3)]
    with pytest.raises(ValueError, match="different structures"):
        DomainTopology([[0], [3]], [[0, 0, 0]], ptr)
    with pytest.raises(ValueError, match="finite integers"):
        DomainTopology([[0], [1]], [[0.5, 0, 0]], ptr)


def test_batch_retry_preserves_graphs_and_splits_single_large_structure(monkeypatch):
    from types import SimpleNamespace

    from tace.execution.compile import aot
    from tace.execution.inference import domains

    ambient = torch.backends.cuda.matmul.allow_tf32
    package = SimpleNamespace(
        compile_device=torch.device("cuda"),
        model_dtype=torch.float32,
        metadata={
            "tace_matmul": "ieee" if ambient else "tf32",
            "tace_domain_depth": "1",
            "tace_independent_efs": "1",
            "tace_export_num_graphs": "2",
        },
        input_keys=("energy_owner",),
        output_keys=("node_energy", "forces", "stress"),
        fixed_inputs=(),
        fidelity_idx=0,
        cutoff=3.0,
    )
    monkeypatch.setattr(domains, "require_cuda", lambda: None)
    monkeypatch.setattr(aot, "load_aotinductor", lambda *a, **kw: package)
    potential = domains.DomainPotential("unused.pt2", devices=[0])
    ptr = np.cumsum([0, 1, 7, 2, 1, 3, 2, 1])
    n, b = int(ptr[-1]), len(ptr) - 1
    x = torch.arange(1, n + 1, dtype=torch.float64)
    cell = torch.diag_embed(
        torch.arange(1, b + 1, dtype=x.dtype)[:, None].expand(-1, 3)
    )
    frame = dict(
        positions=torch.stack([x, x, x], 1),
        lattice=cell,
        pbc=torch.ones(b, 3, dtype=torch.bool),
        ptr=ptr,
        node_type=np.zeros(n, dtype=int),
        fidelity_idx=np.arange(b),
    )
    top = DomainTopology(np.empty((2, 0), int), np.empty((0, 3), int), ptr)
    failures = []

    def evaluate(device, topology, graph, core, targets, fields):
        if len(potential.devices) > 1:
            assert torch.backends.cuda.matmul.allow_tf32 != ambient
        ids = slice(ptr[graph.start], ptr[graph.stop])
        count = ids.stop - ids.start if core is None else len(core)
        if count > 3:
            failures.append((graph.stop - graph.start, count))
            return None
        if core is None:
            nodes, owned = ids, None
            stresses = (
                cell[graph] * torch.from_numpy(np.diff(ptr)[graph])[:, None, None]
            )
            forces = x[ids, None].expand(-1, 3)
        else:
            nodes, _, _, owned = topology.domain(core, graph.start, 1)
            stresses = cell[graph] * count
            forces = x[nodes, None].expand(-1, 3) * torch.from_numpy(owned)[:, None]
        return nodes, owned, x[nodes], forces, stresses

    monkeypatch.setattr(potential, "_run", evaluate)
    for call in range(2):
        failures.clear()
        result = potential(frame, topology=top)
        if call == 0:
            assert failures[0] == (b, n)
        else:
            assert not failures
        torch.testing.assert_close(result["node_energy"], x)
        torch.testing.assert_close(
            result["energy"],
            torch.stack([x[lo:hi].sum() for lo, hi in zip(ptr, ptr[1:])]),
        )
        torch.testing.assert_close(result["forces"], x[:, None].expand(-1, 3))
        torch.testing.assert_close(
            result["stress"], cell * torch.from_numpy(np.diff(ptr))[:, None, None]
        )
    potential = domains.DomainPotential("unused.pt2", devices=[0, 1])
    monkeypatch.setattr(potential, "_run", evaluate)
    torch.testing.assert_close(potential(frame, topology=top), result)
    assert torch.backends.cuda.matmul.allow_tf32 == ambient


def test_split_connected_work_only_when_the_halo_is_smaller():
    for n, steps, expected_parts in ((384, range(1, 46), 3), (132, range(1, 132), 1)):
        dst = np.tile(np.arange(n), len(steps))
        src = (dst + np.repeat(steps, n)) % n
        top = DomainTopology(np.stack([src, dst]), np.zeros((len(src), 3), int), [0, n])
        pos = np.zeros((n, 3))
        pos[:, 0] = np.arange(n)
        plan = top.partition(pos, graph=0, depth=2, parts=3)
        assert len(plan) == expected_parts
        np.testing.assert_array_equal(
            np.sort(np.concatenate([core for core, _ in plan])), np.arange(n)
        )


def test_device_rows_preserve_directed_edges_and_images():
    from tace.execution.inference.exchange import _device_rows

    pos = np.arange(18).reshape(6, 3)
    matrix = torch.tensor(
        [
            [3, 0, 0],
            [2, 5, -12],
            [1, -12, -12],
            [3, 4, -12],
            [0, 5, -12],
            [4, -12, -12],
        ],
        dtype=torch.int32,
    )
    counts = torch.tensor([3, 2, 1, 2, 2, 1])
    shifts = torch.zeros(6, 3, 3, dtype=torch.int32)
    shifts[0, 1, 2], shifts[0, 2, 1] = 1, 1
    shifts[1, 0, 0], shifts[2, 0, 0] = -2, 2
    pbc = torch.tensor([True, False, True])
    src, slot = (torch.arange(3) < counts[:, None]).nonzero(as_tuple=True)
    dst, images = matrix[src, slot], shifts[src, slot] * pbc
    keep = (src != dst) | images.any(1)
    top = DomainTopology(torch.stack((src[keep], dst[keep])), images[keep], [0, 6])
    for size in (1, 3):
        owners = torch.from_numpy(host_domains.spatial_owners(pos, size))
        for rank in range(size):
            expected = top.rank_rows(pos, rank, size)
            result = _device_rows(matrix, counts, shifts, owners, rank, size, pbc)
            for actual, reference in zip(result, expected, strict=True):
                np.testing.assert_array_equal(actual.numpy(), reference)


@pytest.mark.parametrize("pbc", [[True, True, True], [False, True, True], [False] * 3])
def test_search_halo_includes_all_periodic_sources(pbc):
    from tace.dataset.neighbors import get_neighborhood
    from tace.execution.host_domains import search_atoms

    rng = np.random.default_rng(27)
    pbc = np.array(pbc)
    cell = np.array([[30, 0, 0], [4, 4.1, 0], [0.5, 1.5, 2.7]])
    pos = rng.random((200, 3)) @ cell
    pos[::13] += 2 * cell[1]
    cutoff = 3.2
    (src, dst), _, _, _ = get_neighborhood(pos, cutoff, pbc, cell)
    owners = host_domains.spatial_owners(pos, 4)
    for rank in range(4):
        owned = np.flatnonzero(owners == rank)
        ids = search_atoms(pos, cell, pbc, owned, cutoff)
        assert ids is not None and len(ids) < len(pos)
        assert np.isin(owned, ids).all()
        assert np.isin(src[owners[dst] == rank], ids).all()


@pytest.mark.parametrize("thin", [True, False])
def test_rank_search_matches_full_periodic_image_multiset(thin):
    pytest.importorskip("nvalchemiops.torch.neighbors")
    from tace.dataset.neighbors import get_neighborhood
    from tace.execution.inference.exchange import _geometry_rows

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cell = np.array([[24, 0, 0], [2, 4.2, 0], [-1, 1, 2.6]])
    if not thin:
        cell *= np.array([[2], [3], [4]])
    pos = np.random.default_rng(41).random((140 if thin else 2400, 3)) @ cell
    pos[::5] -= 2 * cell[2]
    flags = [[True] * 3, [True, False, True]] if thin else [[True] * 3]
    for flags_i in flags:
        pbc = np.array(flags_i)
        (src, dst), images, _, _ = get_neighborhood(pos, 3.1, pbc, cell)
        expected = sorted(map(tuple, np.column_stack((src, dst, images))))
        result = []
        for rank in range(3):
            ids, index, shifts, _ = _geometry_rows(
                pos, cell[None], pbc[None], 3.1, rank, 3, device
            )
            rows = torch.cat((ids[index].T, shifts), dim=1).cpu().tolist()
            result.extend(map(tuple, rows))
        assert sorted(result) == expected


def test_single_rank_exchange_without_process_group():
    from tace.execution.inference.exchange import _GhostRows

    rows = _GhostRows(torch.arange(4), np.array([0]), None)
    features = torch.randn(4, 3)
    out = torch.empty_like(features)
    rows.forward_exchange(features, out, 3)
    torch.testing.assert_close(out, features)
    rows.reverse_exchange(out, features, 3)
    torch.testing.assert_close(features, out)


def _exchange_adjoint(rank, rendezvous):
    import torch.distributed as dist

    from tace.execution.inference.exchange import _GhostRows

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3)
    try:
        n = 10
        rng = np.random.default_rng(15)
        src = np.array([1, 1, 0, 0, 4, 7, 9, 9, 0, 5, 7, 8, 3])
        dst = np.array([0, 0, 7, 4, 9, 3, 0, 2, 8, 1, 8, 7, 2])
        shifts = rng.integers(-2, 3, (len(src), 3))
        top = DomainTopology(np.stack((src, dst)), shifts, [0, n])
        ids, index, offsets, receive = top.rank_rows(rng.normal(size=(n, 3)), rank, 3)
        owned = len(ids) - sum(receive)
        expect = np.flatnonzero(np.isin(dst, ids[:owned]))
        expect = expect[dst[expect].argsort(kind="stable")]
        np.testing.assert_array_equal(ids[index], np.stack((src[expect], dst[expect])))
        np.testing.assert_array_equal(offsets, shifts[expect])
        ids = torch.from_numpy(ids)
        comm = _GhostRows(ids, receive, None)
        features = torch.arange(n * 3, dtype=torch.float64).reshape(n, 3)
        primal = features[ids].clone()
        primal[owned:] = 0
        result = torch.empty_like(primal)
        comm.forward_exchange(primal, result, 3)
        torch.testing.assert_close(result, features[ids])
        cotangent = features[ids] * (1 + rank)
        comm.reverse_exchange(cotangent, result, 3)
        global_grad = torch.zeros_like(features).index_add_(0, ids, cotangent)
        dist.all_reduce(global_grad)
        torch.testing.assert_close(result[:owned], global_grad[ids[:owned]])
        assert not result[owned:].count_nonzero()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires Gloo",
)
def test_unequal_boundary_rows_and_their_transpose(tmp_path):
    torch.multiprocessing.spawn(
        _exchange_adjoint, args=((tmp_path / "exchange").as_uri(),), nprocs=3, join=True
    )


def test_center_energy_derivatives_match_position_and_strain(monkeypatch):
    from tace.execution.compile import aot
    from tace.execution.compile.wrapper import FlatTorchModel
    from tace.execution.fusion.edge_forces import FlatDomainForceModel
    from tace.utils.env import ACCELERATION_ENV
    from tests.execution.test_tace_plan import make_model

    for flag in ACCELERATION_ENV.values():
        monkeypatch.setenv(flag, "0")
    torch.manual_seed(17)
    model = aot.as_compile_tensor_model(
        make_model().double().eval().requires_grad_(False)
    )
    keys = aot.graph_aoti_input_keys(model)
    outputs = model._output_keys()
    reference = FlatTorchModel(model, keys, outputs).eval()
    owned_keys = (*keys, "energy_owner")
    owned_model = FlatDomainForceModel(model, owned_keys, outputs).eval()
    depth = len(model.readout_fn.representation.interactions)
    n = 12
    ids = torch.arange(n)
    nxt = (ids + 1) % n
    idx = torch.stack((torch.cat((ids, nxt)), torch.cat((nxt, ids))))
    shift = torch.zeros(2 * n, 3, dtype=torch.long)
    shift[n - 1, 0], shift[-1, 0] = 1, -1
    pos = torch.stack(
        (1.7 * ids.double(), 0.15 * ids.double().sin(), 0.1 * ids.double().cos()), 1
    )
    frame = dict(
        positions=pos,
        node_type=ids % 2,
        edge_index=idx,
        edge_shifts=shift,
        ptr=torch.tensor([0, n]),
        batch=torch.zeros_like(ids),
        pbc=torch.ones(1, 3, dtype=torch.bool),
        lattice=torch.diag(torch.tensor([n * 1.7, 9, 8], dtype=torch.float64))[None],
        fidelity_idx=torch.tensor([0]),
    )
    aot.ensure_sample_inputs(frame, keys, model)
    wanted = dict(
        zip(outputs, reference(*(frame[k].clone() for k in keys)), strict=True)
    )
    top = DomainTopology(idx, shift, [0, n])
    found = {k: torch.zeros_like(v) for k, v in wanted.items()}
    for core in np.array_split(np.arange(n), 4):
        nodes, local_idx, images, mask = top.domain(core, 0, depth)
        assert len(nodes) < n
        part = dict(
            frame,
            positions=pos[nodes],
            node_type=frame["node_type"][nodes],
            batch=torch.zeros(len(nodes), dtype=torch.long),
            ptr=torch.tensor([0, len(nodes)]),
            edge_index=torch.from_numpy(local_idx).long(),
            edge_shifts=torch.tensor(images, dtype=torch.long),
            energy_owner=torch.from_numpy(mask),
        )
        calculated = dict(
            zip(outputs, owned_model(*(part[k] for k in owned_keys)), strict=True)
        )
        for k, v in calculated.items():
            if k in ("node_energy", "forces"):
                found[k][nodes] += v
            else:
                found[k] += v
    for k, v in wanted.items():
        torch.testing.assert_close(found[k], v, atol=1e-10, rtol=1e-9)
