"""Data handling, equivariance and training for target properties."""

from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.db import connect
from ase.io import write
from e3nn import o3

from tace import export_tace, load_tace
from tace.checkpoint import create_model
from tace.dataset import quantity
from tace.dataset.dataloader import collate_graphs
from tace.dataset.element import build_element_lookup
from tace.dataset.graph import GraphBatch, from_atoms, from_records, read_properties
from tace.dataset.io.read import ASEDatabaseSource, ASEFileSource
from tace.dataset.neighbors import get_neighborhood_batch
from tace.dataset.quantity import (
    DIRECT_PROPERTIES,
    PROPERTIES,
    KeySpecification,
    hessian_pair_indices,
    shape_fn_for_hessian,
)
from tace.models.hessian import AcousticSumRule, prepare_direct_hessian_inputs
from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
from tace.models.spherical.readout import (
    DirectHessianReadout,
    SymmetricRankTwoBasisChange,
    _sparse_symmetric_blocks,
)
from tace.models.spherical.representation import PairRepresentation
from tace.models.utils import get_target_irreps
from tace.training.loss import WeightedSumLoss
from tace.training.loss.common import hessian_loss, prepare_tensor_loss_counts
from tace.training.loss.uncertainty import UncertaintyLoss
from tace.training.metrics import SourceMetrics
from tace.utils.precision import configure_model_precision, torch_default_dtype

DTYPE = torch.float64


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_property_definitions():
    for name, value in vars(quantity).items():
        if name.endswith("_PROPERTIES"):
            assert isinstance(value, tuple), name
            assert all(property_name in PROPERTIES for property_name in value), name
    fields = (
        "ase_name",
        "type",
        "scope",
        "rank",
        "irreps",
        "time_reversal",
        "abbreviation",
        "shape",
        "default_value_fn",
        "requires_periodic_cell",
        "must_be_with",
        "enable_prediction",
        "enable_embedding",
        "first_derivative",
        "second_derivative",
        "requires_grad_with",
    )
    periodic = {"stress", "direct_stress", "atomic_stresses", "polarization"}
    for name, config in PROPERTIES.items():
        assert tuple(config) == fields, name
        assert (name in DIRECT_PROPERTIES) == (
            not (config["first_derivative"] or config["second_derivative"])
        ), name
        assert tuple(config["shape"]) == ("in_data", "shape_fn"), name
        assert config["requires_periodic_cell"] is (name in periodic), name
        for field in (
            "enable_prediction",
            "enable_embedding",
            "first_derivative",
            "second_derivative",
        ):
            assert isinstance(config[field], bool), (name, field)


@pytest.mark.parametrize("parity", [None, False, True])
@pytest.mark.parametrize("hessian", ["hessian", "direct_hessian"])
def test_target_irreps(parity, hessian):
    actual = {
        o3.Irrep(ir)
        for ir in get_target_irreps(["energy", "forces", hessian], parity=parity)
    }
    expected = {o3.Irrep("0e")}
    if hessian == "direct_hessian":
        expected.update((o3.Irrep("1o"), o3.Irrep("2e")))
        if parity is None:
            expected.add(o3.Irrep("1e"))
    assert actual == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_graph_properties(dtype):
    torch.set_default_dtype(dtype)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    keys = KeySpecification()
    keys["energy"] = "reference_energy"
    keys["forces"] = "reference_forces"
    atoms.info["reference_energy"] = 2.0
    atoms.info["forces_weight"] = 3.0
    atoms.arrays["reference_forces"] = np.ones((2, 3))
    properties = ["energy", "forces", "fidelity_idx"]
    actual = read_properties(atoms, keys, properties, periodic_cell=False)
    assert actual["energy"].item() == 2.0
    assert actual["forces"].shape == (2, 3)
    assert actual["forces_weight"].item() == 3.0
    assert actual["energy"].dtype == actual["forces"].dtype == torch.float64
    assert actual["fidelity_idx"].dtype == torch.int64
    for invalid in (np.nan, np.inf, -np.inf):
        atoms.arrays["reference_forces"][0, 0] = invalid
        with pytest.raises(RuntimeError, match="forces.*NaN or infinite"):
            read_properties(atoms, keys, properties, periodic_cell=False)
    del atoms.arrays["reference_forces"]
    actual = read_properties(atoms, keys, properties, periodic_cell=False)
    assert actual["forces_weight"].item() == 0
    assert not actual["forces"].any()
    assert not any(name.endswith("_mask") for name in actual)

    for key, value in (
        ("stress", np.ones(6)),
        ("direct_stress", np.ones(6)),
        ("atomic_stresses", np.ones((2, 3, 3))),
        ("polarization", np.ones(3)),
    ):
        if PROPERTIES[key]["scope"] == "per-atom":
            atoms.arrays[keys[key]] = value
        else:
            atoms.info[keys[key]] = value
        for periodic, cell in ((False, None), (False, [5, 5, 5]), (True, [5, 5, 0])):
            atoms.pbc = [periodic, periodic, False]
            atoms.set_cell(np.zeros((3, 3)) if cell is None else cell)
            if key == "polarization":
                with pytest.raises(RuntimeError, match=key):
                    read_properties(atoms, keys, [key], periodic_cell=False)
            else:
                graph = from_atoms(
                    build_element_lookup([1]),
                    atoms,
                    4.0,
                    keys,
                    [key],
                    [],
                    neighborlist_backend="ase",
                )
                assert not graph[key].any()
                assert graph[f"{key}_weight"].item() == 0
        atoms.pbc = [True, False, False]
        atoms.set_cell([5, 5, 5])
        graph = from_atoms(
            build_element_lookup([1]),
            atoms,
            4.0,
            keys,
            [key],
            [],
            neighborlist_backend="ase",
        )
        assert not any(name.endswith("_mask") for name in graph.keys())
        assert graph[f"{key}_weight"].item() == 1
        atoms.pbc = False
        atoms.info[f"{key}_weight"] = 0.0
        graph = from_atoms(
            build_element_lookup([1]),
            atoms,
            4.0,
            keys,
            [key],
            [],
            neighborlist_backend="ase",
        )
        assert not graph[key].any()
        assert graph[f"{key}_weight"].item() == 0


def _mixed_neighbor_structures():
    """Overlapping coordinates must still belong to separate training graphs."""
    return [
        Atoms(),
        Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]]),
        Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]], cell=[2, 3, 4]),
        Atoms(
            "H2",
            positions=[[0, 0, 0], [0.7, 0, 0]],
            cell=[2, 0, 0],
            pbc=[True, False, False],
        ),
        Atoms(
            "H2",
            positions=[[0, 0, 0], [0.7, 0, 0]],
            cell=[2, 3, 0],
            pbc=[True, True, False],
        ),
        Atoms("H", cell=[0.8, 0.9, 1.1], pbc=True),
        Atoms(),
        Atoms(
            "H2",
            positions=[[5, 0, 0], [-0.7, 0, 0]],
            cell=[[2, 0, 0], [0.8, 3, 0], [0.6, 0.4, 4]],
            pbc=True,
        ),
        Atoms(
            "H2",
            positions=[[5, 0, 6], [-0.7, 0, -6]],
            cell=[[2, 0, 0], [0.8, 3, 0], [0, 0, 0]],
            pbc=[True, True, False],
        ),
        Atoms("H", cell=[-2, 3, 4], pbc=True),
        Atoms(),
    ]


def _neighbor_rows(graph):
    """Compare multisets, including separate images of the same atom pair."""
    return sorted(
        map(tuple, torch.cat((graph.edge_index.T, graph.edge_shifts), dim=1).tolist())
    )


def test_auto_graph_device_preserves_cuda_errors(monkeypatch):
    import tace.dataset.build as module

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(module, "read_records", lambda source, indices: [])

    def cuda_failure(*args, **kwargs):
        assert kwargs["device"] in ("cuda", "cuda:0")
        raise RuntimeError("CUDA initialization failed")

    monkeypatch.setattr(module, "from_records", cuda_failure)
    options = {"neighborlist_backend": "alchemiops"}
    with pytest.raises(RuntimeError, match="CUDA initialization failed"):
        module.create_graphs(
            [object()], None, options, "train", [], storage_mode="memory"
        )
    with pytest.raises(RuntimeError, match="CUDA initialization failed"):
        module.OnTheFlyGraphDataset([object()], options)[0]


@pytest.mark.parametrize("graph_device", [None, 0])
def test_on_the_fly_auto_and_numeric_graph_device(monkeypatch, graph_device):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    neighbors = pytest.importorskip("nvalchemiops.torch.neighbors")
    from tace.dataset.build import OnTheFlyGraphDataset

    structures = _mixed_neighbor_structures()
    options = dict(
        cutoff=3.1,
        keyspec=KeySpecification(),
        target_property=["energy", "forces"],
        embedding_property=[],
    )
    expected = from_records(
        None, structures, neighborlist_backend="matscipy", **options
    )
    observed_devices = []
    original = neighbors.neighbor_list

    def counted(positions, cutoff, **kwargs):
        observed_devices.append(positions.device.index)
        return original(positions, cutoff, **kwargs)

    monkeypatch.setattr(neighbors, "neighbor_list", counted)
    dataset = OnTheFlyGraphDataset(structures, options, graph_device)
    rank_device = torch.cuda.device_count() - 1
    with torch.cuda.device(rank_device):
        actual = dataset.__getitems__(range(len(structures)))
    assert observed_devices
    assert set(observed_devices) == {rank_device if graph_device is None else 0}
    for reference, graph in zip(expected, actual):
        assert _neighbor_rows(graph) == _neighbor_rows(reference)


@pytest.mark.parametrize(
    ("backend", "search_device"),
    [
        ("matscipy", "cpu"),
        ("ase", "cpu"),
        ("alchemiops", "cpu"),
        ("alchemiops", "cuda"),
        ("alchemiops", None),
        ("alchemiops", 0),
    ],
)
def test_packed_neighbor_training_batch(backend, search_device, monkeypatch):
    if search_device in ("cuda", 0) and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    calls = []
    if backend == "alchemiops":
        neighbors = pytest.importorskip("nvalchemiops.torch.neighbors")
        original = neighbors.neighbor_list

        def counted(positions, cutoff, **kwargs):
            calls.append(
                (
                    positions.dtype,
                    kwargs["batch_ptr"].numel() - 1,
                    kwargs["max_neighbors"],
                )
            )
            return original(positions, cutoff, **kwargs)

        monkeypatch.setattr(neighbors, "neighbor_list", counted)

    structures = _mixed_neighbor_structures()
    for index, atoms in enumerate(structures):
        atoms.info["energy"] = float(index)
    cells = np.stack([atoms.cell.array.copy() for atoms in structures])
    positions = [atoms.positions.copy() for atoms in structures]
    element = build_element_lookup([1])
    options = dict(
        cutoff=3.1,
        keyspec=KeySpecification(),
        target_property=["energy", "forces"],
        embedding_property=[],
    )
    expected = [
        from_atoms(element, atoms, neighborlist_backend="matscipy", **options)
        for atoms in structures
    ]
    with patch(
        "tace.dataset.neighbors.get_neighborhood_batch",
        wraps=get_neighborhood_batch,
    ) as dispatch:
        actual = from_records(
            element,
            structures,
            neighborlist_backend=backend,
            device=search_device,
            **options,
        )
    assert dispatch.call_count == 1
    assert len(actual) == len(structures)
    for index, (reference, graph, atoms) in enumerate(
        zip(expected, actual, structures)
    ):
        assert _neighbor_rows(graph) == _neighbor_rows(reference)
        assert graph.positions.dtype == graph.lattice.dtype == torch.float64
        assert graph.edge_index.dtype == graph.edge_shifts.dtype == torch.int64
        assert graph.energy.item() == index
        np.testing.assert_array_equal(graph.lattice[0].numpy(), cells[index])
        np.testing.assert_array_equal(atoms.cell.array, cells[index])
        np.testing.assert_array_equal(atoms.positions, positions[index])
        assert not graph.edge_shifts[:, ~graph.pbc[0]].any()
        source, target = graph.edge_index
        assert not ((source == target) & (graph.edge_shifts == 0).all(dim=1)).any()
    # N=1 still has more than the initial capacity's 128 periodic image edges.
    assert actual[5].edge_index.shape[1] == 156
    if backend == "alchemiops":
        assert calls, (
            "The GPU/CPU NVIDIA ALCHEMI Toolkit-Ops test must not silently use Matscipy"
        )
        assert all(
            dtype == torch.float64 and size == len(structures)
            for dtype, size, _ in calls
        )
        assert len(calls) >= 2 and calls[-1][2] > calls[0][2]

    batch = GraphBatch.from_graphs(actual)
    source, target = batch.edge_index
    assert torch.equal(batch.batch[source], batch.batch[target])
    assert batch.ptr.diff().tolist() == [len(atoms) for atoms in structures]
    np.testing.assert_array_equal(batch.lattice.numpy(), cells)
    assert batch.pbc.tolist() == [atoms.pbc.tolist() for atoms in structures]
    for graph, reference in zip(batch.to_graphs(), expected):
        assert _neighbor_rows(graph) == _neighbor_rows(reference)


@pytest.mark.parametrize("shard_size", [2, 100_000])
@pytest.mark.parametrize("graph_device", [None, [0, 1]])
def test_multi_gpu_graph_batches(
    tmp_path, monkeypatch, capfd, shard_size, graph_device
):
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required")
    pytest.importorskip("nvalchemiops.torch.neighbors")
    import tace.dataset.build as datamodule

    structures = _mixed_neighbor_structures()
    for index, atoms in enumerate(structures):
        atoms.info["energy"] = float(index)
    options = dict(
        cutoff=3.1,
        keyspec=KeySpecification(),
        target_property=["energy", "forces"],
        embedding_property=[],
    )
    expected = from_records(
        None, structures, neighborlist_backend="matscipy", **options
    )
    if shard_size == 2:
        import tarfile

        from ase.io import write

        from tace.dataset.io.read import read_all_files

        archive = tmp_path / "source.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, items in (("first", structures[:6]), ("second", structures[6:])):
                path = tmp_path / f"{name}.traj"
                write(path, items)
                tar.add(path, arcname=path.name)
        structures = read_all_files(
            archive,
            options["target_property"],
            options["keyspec"],
            stream=True,
            record_cache_dir=tmp_path / "staging",
            limit=len(expected),
        )
    assigned, reporters = [], []
    executor = datamodule.ProcessPoolExecutor
    progress = datamodule.GraphProgress

    def record_worker(*args, **kwargs):
        assigned.append(kwargs["max_workers"])
        return executor(*args, **kwargs)

    def record_progress(*args, **kwargs):
        reporter = progress(*args, **kwargs)
        reporters.append(reporter)
        return reporter

    monkeypatch.setattr(datamodule, "ProcessPoolExecutor", record_worker)
    monkeypatch.setattr(datamodule, "GraphProgress", record_progress)

    def no_parent_graph_work(*args, **kwargs):
        raise AssertionError("Read and assemble graphs in GPU workers, not the parent")

    monkeypatch.setattr(datamodule, "read_records", no_parent_graph_work)
    monkeypatch.setattr(datamodule, "from_records", no_parent_graph_work)
    # A stale runtime probe in the parent must not hide NVML-visible GPUs from
    # either auto selection or explicit device lists. Spawned workers initialize
    # independently and execute the real CUDA neighbor kernels below.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    directories = [tmp_path / "a", tmp_path / "b"]
    dataset = datamodule.create_graphs(
        structures,
        None,
        options,
        "train",
        directories,
        global_batch=4,
        shard_size=shard_size,
        device=graph_device,
    )
    assert assigned == [2]
    assert not list((tmp_path / "staging").glob("*"))
    assert len(dataset) == len(expected)
    assert len(reporters) == 1
    assert reporters[0].count == reporters[0].bar.n == len(expected)
    assert reporters[0].bar.disable
    output = capfd.readouterr().err
    assert "train graphs:" in output
    assert f"{len(expected)}/{len(expected)}" in output
    assert "train_shard" not in output
    assert len(dataset.lmdb_paths) == (6 if shard_size == 2 else 2)
    assert {path.parent for path in dataset.lmdb_paths} == set(directories)
    assert all("_part_shard" in path.name for path in dataset.lmdb_paths)
    np.testing.assert_array_equal(
        dataset.get_sizes(), [(graph.num_nodes, graph.num_edges) for graph in expected]
    )
    for reference, actual in zip(expected, dataset):
        assert _neighbor_rows(actual) == _neighbor_rows(reference)
        for name in (
            "energy",
            "positions",
            "lattice",
            "pbc",
            "atomic_numbers",
            "num_neighbors",
        ):
            torch.testing.assert_close(actual[name], reference[name], rtol=0, atol=0)
    dataset.close()

    def no_workers(*args, **kwargs):
        raise AssertionError("A complete cache must not start GPU workers")

    monkeypatch.setattr(datamodule, "ProcessPoolExecutor", no_workers)
    monkeypatch.setattr(datamodule, "GraphProgress", no_workers)
    cached = datamodule.create_graphs(
        None, None, options, "train", directories, device="all"
    )
    assert len(cached) == len(expected)
    assert not capfd.readouterr().err
    cached.close()


def test_packed_neighbor_inputs_and_fallback():
    positions = torch.tensor([[0, 0, 0], [0.5, 0, 0]], dtype=torch.float32)
    edges, shifts, edge_ptr = get_neighborhood_batch(
        positions, torch.tensor([0, 0, 2, 2]), 1.0
    )
    assert edges.dtype == shifts.dtype == edge_ptr.dtype == np.int64
    assert edge_ptr.tolist() == [0, 0, 2, 2]
    for ptr in ([0, 0, 0], [0]):
        empty = get_neighborhood_batch(np.empty((0, 3)), ptr, 1.0)
        assert [array.shape for array in empty] == [(2, 0), (0, 3), (len(ptr),)]
    for ptr in ([1, 2], [0, 3], [0.0, 2.0], [0, 2, 1, 2]):
        with pytest.raises(ValueError, match="ptr"):
            get_neighborhood_batch(positions, ptr, 1.0)
    for cutoff in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="cutoff"):
            get_neighborhood_batch(positions, [0, 2], cutoff)
    with pytest.raises(ValueError, match="nonsingular"):
        get_neighborhood_batch(positions, [0, 2], 1.0, True, np.diag([1, 1, 0]))
    with patch(
        "tace.dataset.neighbors.build_alchemiops_batch",
        side_effect=NotImplementedError("test unsupported combination"),
    ):
        with pytest.warns(RuntimeWarning, match="falling back to Matscipy"):
            fallback = get_neighborhood_batch(
                positions, [0, 0, 2, 2], 1.0, backend="alchemiops"
            )
    for expected, actual in zip((edges, shifts, edge_ptr), fallback):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_property_scopes(dtype, device):
    torch.set_default_dtype(dtype)
    keys = KeySpecification()
    targets = ["edge_forces", "hessian", "direct_hessian"]
    assert PROPERTIES["edge_forces"]["scope"] == "per-edge"
    assert all(PROPERTIES[key]["scope"] == "per-pair" for key in targets[1:])
    assert keys["edge_forces"] == "edge_forces"
    structures = [
        Atoms("H3", positions=[[0, 0, 0], [0, 0, 1], [0, 0, 2]]),
        Atoms("H2", positions=[[0, 0, 0], [0, 0, 3]]),
        Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]]),
    ]
    graphs = []
    for atoms, num_edges in zip(structures, (4, 0, 2)):

        def graph():
            return from_atoms(
                build_element_lookup([1]),
                atoms,
                1.25,
                keys,
                targets,
                [],
                neighborlist_backend="ase",
            )

        missing = graph()
        assert missing.edge_index.shape[1] == num_edges
        assert missing.edge_forces.shape == (num_edges, 3)
        assert (
            missing.hessian.shape
            == missing.direct_hessian.shape
            == (len(atoms) ** 2, 3, 3)
        )
        assert all(missing[f"{key}_weight"].item() == 0 for key in targets)
        atoms.info["edge_forces"] = np.arange(3 * num_edges).reshape(num_edges, 3)
        for key in targets[1:]:
            atoms.info[key] = np.eye(3 * len(atoms))
        graphs.append(graph())
        torch.testing.assert_close(
            graphs[-1].edge_forces,
            torch.tensor(atoms.info["edge_forces"], dtype=torch.float64),
        )
        atoms.info["edge_forces"] = np.zeros((len(atoms) ** 2, 3))
        with pytest.raises(RuntimeError, match="per-edge property requires"):
            graph()

    batch = GraphBatch.from_graphs(graphs).to(device)
    assert batch.edge_forces.shape == (6, 3)
    assert batch.hessian.shape == batch.direct_hessian.shape == (17, 3, 3)
    # Edge order need not be grouped by structure.
    order = torch.tensor([4, 0, 5, 1, 2, 3], device=device)
    batch.edge_index = batch.edge_index[:, order]
    batch.edge_shifts = batch.edge_shifts[order]
    batch.edge_forces = batch.edge_forces[order]
    edge_graph = batch.batch[batch.edge_index[0]]
    counts = batch.ptr.diff().square()
    pair_graph = torch.repeat_interleave(torch.arange(3, device=device), counts)
    for key in targets:
        batch[f"{key}_weight"][-1] = 0
        graph_index = edge_graph if key == "edge_forces" else pair_graph
        error = batch[key].new_tensor([2, 3, 100])[graph_index]
        prediction = batch[key] + error.reshape((-1,) + (1,) * (batch[key].ndim - 1))
        metric = SourceMetrics("test", [], [key]).to(device)
        metric.update({key: prediction}, batch)
        expected = 2.0 if key == "edge_forces" else (9 * 2 + 4 * 3) / 13
        assert metric.compute()[f"test/{key}_mae"].item() == pytest.approx(
            expected * 1000
        )
        assert metric.moments[0, 0, 2].item() == (12 if key == "edge_forces" else 117)

    # Periodic images are separate edges, not additional per-pair entries.
    atoms = Atoms("H", cell=[1, 1, 1], pbc=True)
    graph = from_atoms(
        build_element_lookup([1]),
        atoms,
        1.1,
        keys,
        targets,
        [],
        neighborlist_backend="ase",
    )
    assert graph.edge_forces.shape == (6, 3)
    assert graph.hessian.shape == graph.direct_hessian.shape == (1, 3, 3)


def check_hessian_layouts(n, dtype, device):
    matrix = torch.arange(9 * n * n, dtype=dtype, device=device).reshape(3 * n, 3 * n).T
    blocks = matrix.reshape(n, 3, n, 3).permute(0, 2, 1, 3).contiguous()
    for value in (matrix, matrix.flatten(), blocks, blocks.reshape(n * n, 3, 3)):
        result = shape_fn_for_hessian(value, n)
        torch.testing.assert_close(result, blocks.reshape(-1, 3, 3))
        assert result.is_contiguous()
        assert result.dtype == dtype and result.device == matrix.device


def check_hessian_invalid_shape(shape):
    with pytest.raises(ValueError, match="Invalid Hessian shape"):
        shape_fn_for_hessian(torch.zeros(shape), 2)


def check_hessian_data_roundtrip(tmp_path, key):
    matrix = np.arange(81, dtype=float).reshape(9, 9)
    blocks = matrix.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3)
    structures = []
    with connect(tmp_path / f"{key}.db") as database:
        for value in (matrix, matrix.ravel(), blocks, blocks.reshape(9, 3, 3)):
            atoms = Atoms("H3", positions=[[0, 0, 0], [0, 0, 1], [0, 1, 0]])
            atoms.info[key] = value
            database.write(atoms, data=atoms.info)
            structures.append(atoms)
    write(tmp_path / f"{key}.xyz", structures)
    expected = torch.from_numpy(blocks.reshape(9, 3, 3))
    for reader, filename in (
        (ASEDatabaseSource, f"{key}.db"),
        (ASEFileSource, f"{key}.xyz"),
    ):
        restored = reader(str(tmp_path / filename))
        assert len(restored) == 4
        for atoms in restored:
            graph = from_atoms(
                build_element_lookup([1]),
                atoms,
                4.0,
                KeySpecification(),
                [key],
                [],
                neighborlist_backend="ase",
            )
            torch.testing.assert_close(graph[key], expected)
            assert graph[key].is_contiguous()


def make_graph(n, labeled=True, key="direct_hessian"):
    atoms = Atoms(numbers=[1] * n, positions=np.arange(n * 3).reshape(n, 3) * 0.2)
    if labeled:
        atoms.info["reference_hessian"] = np.eye(3 * n)
    keys = KeySpecification()
    keys[key] = "reference_hessian"
    return from_atoms(
        build_element_lookup([1]),
        atoms,
        4.0,
        keys,
        [key],
        [],
        neighborlist_backend="ase",
    )


def check_hessian_batch(key):
    graphs = [
        make_graph(2, key=key),
        make_graph(4, key=key),
        make_graph(1, labeled=False, key=key),
    ]
    batch = GraphBatch.from_graphs(graphs)
    assert batch[key].shape == (21, 3, 3)
    assert "direct_hessian_pair_index" not in batch
    assert batch[f"{key}_weight"].tolist() == [1, 1, 0]
    assert not batch[key][-1].any()


def check_direct_hessian_missing_uncertainty(device):
    label = (
        GraphBatch.from_graphs(
            [make_graph(2, labeled=False), make_graph(4, labeled=False)]
        )
        .to(device)
        .copy()
    )
    prediction = torch.ones_like(label["direct_hessian"], requires_grad=True)
    loss = UncertaintyLoss([{"type": "mse_direct_hessian"}]).to(device)
    value = loss({"direct_hessian": prediction}, label)
    value.backward()
    assert value == 0
    assert not prediction.grad.any()
    assert loss.log_sigmas["direct_hessian"].grad == 0


def check_hessian_invalid_labels(key):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    atoms.info["reference"] = np.eye(6)
    keys = KeySpecification()
    keys[key] = "reference"
    for invalid in (np.nan, np.inf, -np.inf):
        atoms.info["reference"][0, 1] = invalid
        with pytest.raises(RuntimeError, match=f"{key}.*NaN or infinite"):
            from_atoms(
                build_element_lookup([1]),
                atoms,
                4.0,
                keys,
                [key],
                [],
                neighborlist_backend="ase",
            )


def check_direct_hessian_loss(device, loss, reduction):
    label = GraphBatch.from_graphs([make_graph(2), make_graph(4)]).to(device).copy()
    target = label["direct_hessian"]
    prediction = (
        target + torch.cat((torch.ones(4, 3, 3), 2 * torch.ones(16, 3, 3))).to(target)
    ).requires_grad_()
    fn = WeightedSumLoss(
        [{"type": f"{loss}_direct_hessian", "reduction": reduction}],
    )
    value = fn({"direct_hessian": prediction}, label)
    prepared_value = fn(
        {"direct_hessian": prediction},
        prepare_tensor_loss_counts(label, ["direct_hessian"]),
    )
    torch.testing.assert_close(prepared_value, value)
    torch.testing.assert_close(
        torch.autograd.grad(prepared_value, prediction)[0],
        torch.autograd.grad(value, prediction, retain_graph=True)[0],
    )
    a, b = {
        "mse": (1, 4),
        "mae": (1, 2),
        "l2mae": (3, 6),
        "huber": (0.00995, 0.01995),
    }[loss]
    expected = (a + b) / 2 if reduction == "structure" else (4 * a + 16 * b) / 20
    torch.testing.assert_close(value, value.new_tensor(expected))
    value.backward()
    assert torch.isfinite(prediction.grad).all()
    label["direct_hessian_weight"][0] = 0
    target[:4] = torch.nan
    prediction.grad = None
    value = fn({"direct_hessian": prediction}, label)
    torch.testing.assert_close(value, value.new_tensor(b))
    value.backward()
    assert not prediction.grad[:4].any() and torch.isfinite(prediction.grad).all()
    label["direct_hessian_weight"].zero_()
    prediction.grad = None
    value = fn({"direct_hessian": prediction}, label)
    prepared_value = fn(
        {"direct_hessian": prediction},
        prepare_tensor_loss_counts(label, ["direct_hessian"]),
    )
    torch.testing.assert_close(prepared_value, value)
    value.backward()
    assert value == 0 and not prediction.grad.any()


def check_direct_hessian_l2mae_weights(device, reduction):
    label = GraphBatch.from_graphs([make_graph(2), make_graph(3)]).to(device).copy()
    target = label["direct_hessian"]
    label["entropy"][:] = torch.tensor([2, 3], device=device)
    prediction = target.clone()
    prediction[0, 0, :2] += torch.tensor([3, 4], device=device)
    prediction[4, 1, 0] += 12
    prediction.requires_grad_()
    value = hessian_loss(
        {"direct_hessian": prediction}, label, "direct_hessian", "l2mae", reduction
    )
    expected = (
        (2 * 5 / 4 + 3 * 12 / 9) / 2
        if reduction == "structure"
        else (2 * 5 + 3 * 12) / 13
    )
    torch.testing.assert_close(value, value.new_tensor(expected))
    value.backward()
    assert torch.isfinite(prediction.grad).all()
    assert not prediction.grad[2].any()


def check_direct_hessian_huber_threshold(device, delta):
    label = GraphBatch.from_graphs([make_graph(1)]).to(device).copy()
    error = (
        label["direct_hessian"]
        .new_tensor([-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3])
        .reshape(1, 3, 3)
        * delta
    )
    label["direct_hessian_weight"][:] = 3
    prediction = (label["direct_hessian"] + error).requires_grad_()
    loss = WeightedSumLoss(
        [{"type": "huber_direct_hessian", "delta": delta}],
    )
    value = loss({"direct_hessian": prediction}, label)
    expected = (
        3
        * torch.where(
            error.abs() <= delta,
            error.square() / 2,
            delta * (error.abs() - delta / 2),
        ).mean()
    )
    torch.testing.assert_close(value, expected)
    value.backward()
    assert torch.isfinite(prediction.grad).all()


def direct_hessian_output(
    head,
    representation,
    features,
    positions,
    ptr,
    batch,
    node_type,
    fidelity,
    lattice=None,
    pbc=None,
):
    data = dict(positions=positions, ptr=ptr)
    data["lattice"] = (
        positions.new_zeros((ptr.numel() - 1, 3, 3)) if lattice is None else lattice
    )
    if pbc is not None:
        data["pbc"] = pbc
    data = prepare_direct_hessian_inputs(data, representation.cutoff)
    edge_index = data["direct_hessian_pair_index"][:, data["direct_hessian_edge_pairs"]]
    edge_feats = representation(
        features,
        node_type,
        positions,
        edge_index,
        data["direct_hessian_edge_shifts"],
        data["lattice"],
        batch,
    )
    return head(
        features,
        edge_feats,
        ptr,
        batch,
        fidelity,
        data["direct_hessian_pair_index"],
        data["direct_hessian_edge_pairs"],
    )


def test_rank_two_cartesian_readouts(device):
    basis = torch.cat(
        [
            o3.wigner_3j(1, 1, l, dtype=torch.float64, device=device)
            * (2 * l + 1) ** 0.5
            for l in range(3)
        ],
        dim=-1,
    )
    head = DirectHessianReadout("0e + 1e + 2e", "0e + 1e + 2e", 1, 1).to(device)
    torch.testing.assert_close(head.basis, basis, rtol=1e-15, atol=1e-15)
    features = torch.randn(4, 9, dtype=basis.dtype, device=device)
    expected = torch.einsum("bk,ijk->bij", features, basis)
    torch.testing.assert_close(head.to_cartesian(features, None), expected)
    symmetric = SymmetricRankTwoBasisChange().to(device)(
        features[:, 0], features[:, 4:]
    )
    torch.testing.assert_close(symmetric, (expected + expected.mT) / 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_acoustic_sum_rule(device, dtype):
    sizes = (1, 3, 4)
    ptr = torch.tensor([0, 1, 4, 8], device=device)
    data = dict(
        ptr=ptr,
        batch=torch.repeat_interleave(torch.arange(3, device=device), ptr.diff()),
        direct_hessian_pair_index=hessian_pair_indices(ptr),
    )
    raw = torch.randn(26, 3, 3, dtype=dtype, device=device, requires_grad=True)
    project = AcousticSumRule()
    inputs, reference = [], []
    for n, chunk in zip(sizes, raw.split([n * n for n in sizes])):
        blocks = chunk.reshape(n, n, 3, 3)
        blocks = (blocks + blocks.permute(1, 0, 3, 2)) * 0.5
        inputs.append(blocks.reshape(-1, 3, 3))
        p = torch.eye(n, dtype=torch.float64, device=device) - 1 / n
        expected = torch.einsum("ij,jkab,kl->ilab", p, blocks.double(), p).to(dtype)
        reference.append(expected.reshape(-1, 3, 3))
        dense = project(blocks)
        torch.testing.assert_close(dense, expected)
        assert torch.equal(dense, dense.permute(1, 0, 3, 2))

    actual = project(torch.cat(inputs), data)
    expected = torch.cat(reference)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(project(actual, data), actual)
    for n, chunk in zip(sizes, actual.split([n * n for n in sizes])):
        blocks = chunk.reshape(n, n, 3, 3)
        torch.testing.assert_close(blocks.sum(1), torch.zeros_like(blocks[:, 0]))
        assert torch.equal(blocks, blocks.permute(1, 0, 3, 2))

    probe = torch.randn_like(raw)

    def derivatives(value):
        grad = torch.autograd.grad((value.sin() * probe).sum(), raw, create_graph=True)[
            0
        ]
        return grad, torch.autograd.grad(grad, raw, probe, retain_graph=True)[0]

    torch.testing.assert_close(derivatives(actual), derivatives(expected))


def check_direct_hessian_readout_symmetries(device, interaction_type):
    radial = deepcopy(DEFAULT_MODEL_CONFIG["radial_basis"])
    radial["hidden"] = [4]
    with torch_default_dtype(torch.float64):
        representation = PairRepresentation(
            "2x0e+2x1o+2x2e",
            o3.Irreps.spherical_harmonics(2),
            "2x0e+2x1e+2x2e",
            2,
            [1, 8],
            16.0,
            radial,
            interaction_type=interaction_type,
            mlp_type="mlp_v2",
        ).to(device)
        head = DirectHessianReadout(
            representation.irreps_in, representation.irreps_out, 2, 2
        ).to(device)
    x = torch.randn(
        4, head.irreps_in.dim, dtype=torch.float64, device=device, requires_grad=True
    )
    positions = torch.randn(
        4, 3, dtype=torch.float64, device=device, requires_grad=True
    )
    ptr = torch.tensor([0, 3, 4], device=device)
    batch = torch.tensor([0, 0, 0, 1], device=device)
    node_type = torch.tensor([0, 1, 0, 1], dtype=torch.long, device=device)
    fidelity = torch.tensor([0, 0, 0, 1], device=device)
    expected = direct_hessian_output(
        head, representation, x, positions, ptr, batch, node_type, fidelity
    )
    blocks = expected[:9].reshape(3, 3, 3, 3)
    torch.testing.assert_close(blocks, blocks.permute(1, 0, 3, 2))
    assert (blocks[0, 1] - blocks[0, 1].T).abs().max() > 1e-8
    for sign in (1, -1):
        rotation = sign * o3.rand_matrix(dtype=torch.float64, device=device)
        with torch_default_dtype(torch.float64):
            d = head.irreps_in.D_from_matrix(rotation.cpu()).to(device)
        actual = direct_hessian_output(
            head,
            representation,
            x @ d.T,
            positions @ rotation.T + 1.7,
            ptr,
            batch,
            node_type,
            fidelity,
        )
        torch.testing.assert_close(
            actual, rotation @ expected @ rotation.T, atol=1e-8, rtol=1e-8
        )
    permutation = torch.tensor([2, 0, 1, 3], device=device)
    actual = direct_hessian_output(
        head,
        representation,
        x[permutation],
        positions[permutation],
        ptr,
        batch,
        node_type[permutation],
        fidelity,
    )
    torch.testing.assert_close(
        actual[:9].reshape(3, 3, 3, 3), blocks[permutation[:3]][:, permutation[:3]]
    )
    first = torch.autograd.grad(
        expected.square().sum(), (x, positions), create_graph=True
    )
    second = torch.autograd.grad(sum(t.square().sum() for t in first), (x, positions))
    assert all(torch.isfinite(t).all() for t in first + second)


def check_direct_hessian_node_edge_readouts(device, interaction_type):
    radial = deepcopy(DEFAULT_MODEL_CONFIG["radial_basis"])
    radial.update(hidden=[4], bias=True)
    with torch_default_dtype(torch.float64):
        representation = PairRepresentation(
            "2x0e+2x1o+2x2e",
            o3.Irreps.spherical_harmonics(2),
            "2x0e+2x1e+2x2e",
            2,
            [1, 8],
            4.0,
            radial,
            interaction_type=interaction_type,
        ).to(device)
        head = DirectHessianReadout(
            representation.irreps_in,
            representation.irreps_out,
            2,
            2,
            bias=True,
        ).to(device)
    x = torch.randn(3, head.irreps_in.dim, dtype=torch.float64, device=device)
    positions = x.new_tensor([[0, 0, 0], [1, 0, 0], [0, 0, 1]])
    ptr = torch.tensor([0, 2, 3], device=device)
    batch = torch.tensor([0, 0, 1], device=device)
    node_type = torch.tensor([0, 1, 0], dtype=torch.long, device=device)
    fidelity = torch.tensor([0, 0, 1], device=device)
    output = direct_hessian_output(
        head, representation, x, positions, ptr, batch, node_type, fidelity
    )
    node_blocks = head.to_cartesian(head.node_readout(x), fidelity)
    torch.testing.assert_close(
        output[[0, 3, 4]], (node_blocks + node_blocks.transpose(-1, -2)) / 2
    )

    edge_index = torch.tensor([[0, 1], [1, 0]], device=device)
    edge_feats = representation(
        x,
        node_type,
        positions,
        edge_index,
        x.new_zeros((2, 3)),
        x.new_zeros((2, 3, 3)),
        batch,
    )
    edge_coefficients = head.edge_readout(edge_feats)
    assert edge_coefficients.shape == (2, 18)
    edge_blocks = head.to_cartesian(edge_coefficients, fidelity[edge_index[0]])
    torch.testing.assert_close(
        output[[1, 2]], (edge_blocks + edge_blocks.flip(0).transpose(-1, -2)) / 2
    )

    # No self edge or cross-structure edge reaches the interaction.
    with patch.object(
        representation,
        "forward",
        wraps=representation.forward,
    ) as call:
        direct_hessian_output(
            head, representation, x, positions, ptr, batch, node_type, fidelity
        )
        torch.testing.assert_close(call.call_args.args[3], edge_index)
    positions[1, 0] = 4.1
    outside = direct_hessian_output(
        head, representation, x, positions, ptr, batch, node_type, fidelity
    )
    assert not outside[[1, 2]].any()
    torch.testing.assert_close(outside[[0, 3, 4]], output[[0, 3, 4]])

    # Biases in the radial MLP must not reintroduce messages at the cutoff.
    for interaction in representation.interactions:
        for parameter in interaction.edge_info.parameters():
            if parameter.ndim == 1:
                with torch.no_grad():
                    parameter.fill_(0.2)
    positions[1, 0] = 4.0 - 1e-3
    positions.requires_grad_()
    near = direct_hessian_output(
        head, representation, x, positions, ptr, batch, node_type, fidelity
    )[1]
    first = torch.autograd.grad(near.sum(), positions, create_graph=True)[0]
    second = torch.autograd.grad(first[1, 0], positions)[0]
    assert near.abs().max() < 1e-7
    assert first.abs().max() < 1e-4
    assert second.abs().max() < 0.1


def small_model(
    dtype,
    device,
    joint=False,
    hessian_cutoff=16.0,
    interaction_type="cgtp",
    Lmax=2,
    lmax=2,
    parity=None,
    cartesian=False,
    attenuation=False,
    mlp_norm=None,
):
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    if cartesian:
        config["_target_"] = "tace.models.CartesianTACE"
    targets = ["energy", "forces", "direct_hessian"] if joint else ["direct_hessian"]
    config.update(
        num_layers=2,
        num_channel=2,
        Lmax=Lmax,
        lmax=lmax,
        parity=parity,
        cutoff=4.0,
        fidelity=[{"name": "DFT"}],
        target_property=targets,
    )
    config["radial_basis"].update(hidden=[4], apply_cutoff=False, mlp_norm=mlp_norm)
    config["short_range"]["attenuation"]["enable"] = attenuation
    config["special"]["direct_hessian"]["cutoff"] = hessian_cutoff
    config["special"]["direct_hessian"]["interaction_type"] = interaction_type
    config["readout_emlp"]["hidden"] = [4]
    config["scale_shift"]["enable"] = False
    statistics = [
        dict(atomic_numbers=[1], atomic_energy={1: 0.0}, avg_num_neighbors=2.0)
    ]
    with torch_default_dtype(dtype):
        model = create_model(config, statistics, targets, [])
    return configure_model_precision(model, dtype, device=device)


def test_direct_hessian_attenuation(device):
    model = small_model(torch.float64, device, attenuation=True)
    host = model.readout_fn
    attenuation = host.representation.attenuation
    assert host.pair_representation.attenuation is attenuation
    batch = GraphBatch.from_graphs([make_graph(3)]).to(device).copy()
    prediction = model(batch)["direct_hessian"]
    grad = torch.autograd.grad(prediction.square().sum(), attenuation.raw_exponents)[0]
    assert torch.all(grad.isfinite() & (grad != 0))
    with pytest.raises(RuntimeError) as error:
        small_model(
            torch.float64,
            device,
            interaction_type="o2",
            attenuation=True,
        )
    assert "Attenuation requires a cgtp pair interaction" in str(error.value.__cause__)


def test_hip_pair_live_cg(device, monkeypatch):
    """The fixed-CG program cannot stand in for a live e3nn tensor operand."""
    from tace.models.spherical.edge_interaction import RowwisePairProduct
    from tace.models.spherical.paths import generate_paths

    monkeypatch.setenv("TACE_USE_OEQ", "0")
    x_ir, y_ir = o3.Irreps("2x1o"), o3.Irreps("1x2e")
    paths, out = generate_paths(o3.Irreps("1o"), x_ir, y_ir)
    pair = RowwisePairProduct(x_ir, y_ir, out, paths, shared_weights=False).to(device)
    original = deepcopy(pair.state_dict())
    name, cg = next((n, b) for n, b in pair.named_buffers() if "_w3j_" in n)
    torch.manual_seed(92)
    args = tuple(
        torch.randn(7, d, device=device, requires_grad=True)
        for d in (x_ir.dim, y_ir.dim, pair.weight_numel)
    )
    seed = torch.randn(7, out.dim, device=device)
    assert pair._canonical_cg() and deepcopy(pair)._canonical_cg()
    baseline = pair.tp(*args)
    calls = []
    with pair.contraction.register_forward_hook(lambda *_: calls.append(1)):
        torch.testing.assert_close(pair(*args), baseline)
        assert len(calls) == int(device.type == "cuda")
        calls.clear()
        cg.requires_grad_()
        assert not pair._canonical_cg()

        def grads(value, inputs):
            return torch.autograd.grad((value * seed).sum(), inputs, create_graph=True)

        actual, expected = (
            grads(pair(*args), (cg, *args)),
            grads(pair.tp(*args), (cg, *args)),
        )
        assert actual[0].abs().max() > 0.1
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual[0].square().sum(), args[0]),
            torch.autograd.grad(expected[0].square().sum(), args[0]),
        )
        cg.requires_grad_(False).neg_()
        assert not pair._canonical_cg()
        torch.testing.assert_close(pair(*args), -baseline)
        pair.load_state_dict(deepcopy(pair.state_dict()))
        assert not pair._canonical_cg()  # the replacement checkpoint is noncanonical
        torch.testing.assert_close(pair(*args), -baseline)
        assert not calls
        pair.load_state_dict(original)
        assert pair._canonical_cg()
        replacement = (-0.5 * cg).requires_grad_()
        actual = torch.func.functional_call(pair, {name: replacement}, args)
        torch.testing.assert_close(actual, -0.5 * baseline)
        torch.testing.assert_close(grads(actual, replacement)[0], expected[0])
        assert not calls
    if device.type == "cuda":
        from torch.fx.experimental.proxy_tensor import make_fx

        # The real-mode trace gets the very same tensor object as its example
        # input. Its emitted graph must nevertheless read a different table.
        def live(x, y, w, table):
            return torch.func.functional_call(pair, {name: table}, (x, y, w))

        traced = make_fx(live)(*args, cg)
        torch.testing.assert_close(traced(*args, -cg), -baseline)
    module, local_name = name.rsplit(".", 1)
    parameter = torch.nn.Parameter(cg.clone())
    setattr(pair.get_submodule(module), local_name, parameter)
    assert not pair._canonical_cg()
    torch.testing.assert_close(grads(pair(*args), parameter)[0], expected[0])


def test_cartesian_hip_eqx_pair_matches_native(device, monkeypatch):
    # Rank two has 9 Cartesian components but only 5 spherical components.
    # Include repeated periodic images and a disconnected one-atom graph.
    periodic = Atoms(
        "H2",
        positions=[[0.1, 0.2, 0.3], [1.4, 0.35, 0.2]],
        cell=[[2.5, 0, 0], [0.6, 2.8, 0], [0.3, 0.4, 3.0]],
        pbc=True,
    )
    targets = ["energy", "forces", "direct_hessian"]
    batch = (
        GraphBatch.from_graphs(
            [
                from_atoms(
                    build_element_lookup([1]),
                    a,
                    4.0,
                    KeySpecification(),
                    targets,
                    [],
                    neighborlist_backend="ase",
                )
                for a in (periodic, Atoms("H"))
            ]
        )
        .to(device)
        .copy()
    )
    for key in ("OEQ", "CUE", "LUNA"):
        monkeypatch.setenv("TACE_USE_" + key, "0")
    params = None
    for eqx in ("0", "1"):
        monkeypatch.setenv("TACE_USE_EQX", eqx)
        model = small_model(
            torch.float64, device, joint=True, hessian_cutoff=3.2, cartesian=True
        )
        if params is not None:
            assert params.keys() == dict(model.named_parameters()).keys()
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.copy_(params[name])
        prediction = model(dict(batch))
        outputs = {k: prediction[k] for k in targets}
        probe = torch.linspace(-1, 1, 45, dtype=torch.float64, device=device).view(
            5, 3, 3
        )
        loss = (
            (outputs["direct_hessian"] * probe).sum()
            + outputs["energy"].square().sum()
            + outputs["forces"].square().sum()
        )
        loss.backward()
        grad = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        if params is None:
            params = dict(model.named_parameters())
            ref = {k: v.detach() for k, v in outputs.items()}
            ref_grad = grad
        else:
            assert grad.keys() == ref_grad.keys()
            for k in ref:
                torch.testing.assert_close(outputs[k], ref[k], atol=1e-8, rtol=1e-7)
            for k in grad:
                torch.testing.assert_close(grad[k], ref_grad[k], atol=1e-8, rtol=1e-7)
            # CPU uses the Torch path for either setting; also check conversion
            # removed the spherical row program there, before a later .cuda().
            product = model.readout_fn.pair_representation.interactions[0].rejector
            assert not hasattr(product, "contraction")


@pytest.mark.parametrize("counts", [(1,), (4,), (2, 2), (4, 1, 2)])
def test_direct_hessian_molecular_pairs(device, counts):
    # Coincident distinct atoms, a strict cutoff, and overlapping graphs.
    coordinates = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1 - 1e-7, 0, 0]]
    pos = (
        torch.tensor(
            [xyz for n in counts for xyz in coordinates[:n]],
            dtype=torch.float64,
            device=device,
        )
        + 1e7
    )
    ptr = [0, *np.cumsum(counts)]
    data = dict(positions=pos.requires_grad_(), ptr=torch.tensor(ptr, device=device))
    if len(counts) > 1:
        data["pbc"] = torch.zeros((len(counts), 3), dtype=torch.bool, device=device)
    result = prepare_direct_hessian_inputs(data, 1.0)
    pairs = [
        (i, j) for a, b in zip(ptr, ptr[1:]) for i in range(a, b) for j in range(a, b)
    ]
    expected = torch.tensor(pairs, device=device).T
    torch.testing.assert_close(result["direct_hessian_pair_index"], expected)
    source, target = expected
    ref = (source != target) & ((pos[source] - pos[target]).square().sum(dim=-1) < 1)
    rows = result["direct_hessian_edge_pairs"]
    torch.testing.assert_close(rows, torch.where(ref)[0])
    shifts = result["direct_hessian_edge_shifts"]
    torch.testing.assert_close(shifts, pos.new_zeros((rows.numel(), 3)))
    assert not shifts.requires_grad and "direct_hessian_pair_index" not in data


def test_direct_hessian_large_ragged_pairs(device):
    counts = (513, 512)
    axes = [torch.arange(n, dtype=torch.float64, device=device) for n in counts]
    x = torch.cat(axes)
    pos = torch.stack((x, torch.zeros_like(x), torch.zeros_like(x)), dim=-1)
    ptr = torch.tensor([0, counts[0], sum(counts)], device=device)
    result = prepare_direct_hessian_inputs(dict(positions=pos, ptr=ptr), 1.125)
    expected_rows = []
    base = 0
    for n in counts:
        i = torch.arange(n - 1, device=device)
        expected_rows.extend([base + i * n + i + 1, base + (i + 1) * n + i])
        base += n * n
    rows = result["direct_hessian_edge_pairs"]
    torch.testing.assert_close(rows, torch.cat(expected_rows).sort().values)
    pair_index = result["direct_hessian_pair_index"]
    assert pair_index.shape == (2, base)
    source, target = pair_index[:, rows]
    assert ((source < counts[0]) == (target < counts[0])).all()
    assert ((pos[source, 0] - pos[target, 0]).abs() == 1).all()


@pytest.mark.parametrize("counts", [(3,), (2, 1, 3)])
def test_hessian_packed_readout_dense_oracle(device, counts):
    with torch_default_dtype(torch.float64):
        head = DirectHessianReadout("2x0e+2x1e+2x2e", "2x0e+2x1e+2x2e", 2, 2).to(device)
    n = sum(counts)
    ptr = torch.tensor((0, *np.cumsum(counts)), device=device)
    graph = torch.repeat_interleave(
        torch.arange(len(counts), device=device), torch.tensor(counts, device=device)
    )
    pair = hessian_pair_indices(ptr)
    rows = torch.nonzero(pair[0] != pair[1], as_tuple=True)[0]
    rows = torch.cat((rows, rows[:1], rows[:2])).flip(0)
    x = torch.randn(n, 18, dtype=torch.float64, device=device, requires_grad=True)
    e = torch.randn(len(rows), 18, dtype=x.dtype, device=device, requires_grad=True)
    fid = torch.arange(n, device=device) % 2
    actual = head(x, e, ptr, graph, fid, pair, rows)

    # Select heads independently per source, before converting each image.
    def select(coeff, f):
        parts = coeff.split([2, 6, 10], dim=-1)
        selected = torch.cat(
            [
                p.reshape(-1, 2, d)[torch.arange(len(f), device=device), f]
                for p, d in zip(parts, (1, 3, 5))
            ],
            dim=-1,
        )
        return torch.einsum("pk,abk->pab", selected, head.basis)

    node_values = select(head.node_readout(x), fid)
    edge_values = select(head.edge_readout(e), fid[pair[0, rows]])
    diagonal = torch.nonzero(pair[0] == pair[1], as_tuple=True)[0]
    unsym = (
        actual.new_zeros(actual.shape)
        .index_copy(0, diagonal, node_values)
        .index_add(0, rows, edge_values)
    )
    pieces = []
    for g, size in zip(unsym.split([n * n for n in counts]), counts):
        square = g.reshape(size, size, 3, 3)
        pieces.append((square + square.permute(1, 0, 3, 2)).flatten(0, 1) * 0.5)
    expected = torch.cat(pieces)
    torch.testing.assert_close(actual, expected)
    args = (x, e, *head.parameters())
    probe = torch.randn_like(expected)
    for a, b in zip(
        torch.autograd.grad(actual, args, probe),
        torch.autograd.grad(expected, args, probe),
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("empty", (False, True))
def test_sparse_hessian_assembly_derivatives(device, empty):
    # Out-of-order images, a missing reverse edge, repeated diagonals and
    # isolated atoms. The dense oracle never groups by unordered pair.
    rows = torch.tensor(
        [] if empty else [7, 1, 7, 5, 7, 0, 5, 4, 1], device=device, dtype=torch.long
    )
    reverse = (rows % 4) * 4 + rows // 4
    x = torch.randn(
        len(rows), 3, 3, device=device, dtype=torch.float64, requires_grad=True
    )
    probe = torch.randn(16, 3, 3, device=device, dtype=x.dtype, requires_grad=True)
    direction = torch.randn_like(x)
    dense = x.new_zeros(16, 3, 3).index_add(0, rows, x).view(4, 4, 3, 3)
    expected = ((dense + dense.permute(1, 0, 3, 2)) * 0.5).reshape_as(probe)
    actual = _sparse_symmetric_blocks(x, rows, reverse, 16)
    torch.testing.assert_close(actual, expected)
    square = actual.view(4, 4, 3, 3)
    assert torch.equal(square, square.permute(1, 0, 3, 2))

    def derivatives(y):
        first = torch.autograd.grad((y.sin() * probe).sum(), x, create_graph=True)[0]
        return first, torch.autograd.grad(first, (x, probe), direction)

    torch.testing.assert_close(derivatives(actual), derivatives(expected))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="sparse CUDA readout dispatch"
)
def test_large_sparse_hessian_readout_uses_active_rows():
    device = torch.device("cuda")
    # Two graphs; unequal fidelity at the ends of a pair; repeated images and
    # a one-way contribution. The large public dense output itself is required.
    n = 1024
    ptr = torch.tensor([0, n, n + 1], device=device)
    graph = torch.arange(n + 1, device=device).eq(n).long()
    pair = hessian_pair_indices(ptr)
    rows = ptr.new_tensor([1, 1, n, 2])
    fidelity = torch.arange(n + 1, device=device) % 2
    with torch_default_dtype(torch.float64):
        head = DirectHessianReadout("2x0e+2x1e+2x2e", "2x0e+2x1e+2x2e", 2, 2).to(device)
    x = torch.randn(n + 1, 18, dtype=torch.float64, device=device, requires_grad=True)
    e = torch.randn(len(rows), 18, dtype=x.dtype, device=device, requires_grad=True)
    with patch(
        "tace.models.spherical.readout._sparse_symmetric_blocks",
        wraps=_sparse_symmetric_blocks,
    ) as assembly:
        actual = head(x, e, ptr, graph, fidelity, pair, rows)
    assembly.assert_called_once()
    diag = head.to_cartesian(head.node_readout(x), fidelity)[-1]
    edges = head.to_cartesian(head.edge_readout(e), fidelity[pair[0, rows]])
    block = (edges[0] + edges[1] + edges[2].T) * 0.5
    expected = torch.stack(
        (
            block,
            block.T,
            edges[3] * 0.5,
            edges[3].T * 0.5,
            torch.zeros_like(block),
            (diag + diag.T) * 0.5,
        )
    )
    selected = actual[ptr.new_tensor([1, n, 2, 2 * n, 3, n * n])]
    torch.testing.assert_close(selected, expected)
    probe = torch.randn_like(expected)
    args = (x, e, *head.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(selected, args, probe),
        torch.autograd.grad(expected, args, probe),
    )


def check_direct_hessian_training(device, dtype, joint, loss_name, interaction_type):
    model = small_model(dtype, device, joint, interaction_type=interaction_type)
    data = GraphBatch.from_graphs([make_graph(2), make_graph(4)]).to(device).copy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    values = []
    for _ in range(12):
        optimizer.zero_grad()
        if joint:
            output = model(data)
        else:
            with patch(
                "torch.autograd.grad",
                side_effect=AssertionError("Hessian forward called autograd"),
            ):
                output = model(data)
        loss = hessian_loss(output, data, "direct_hessian", loss_name)
        if joint:
            loss = loss + 0.01 * (
                output["energy"].square().mean() + output["forces"].square().mean()
            )
        loss.backward()
        assert all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
        optimizer.step()
        values.append(loss.item())
    assert values[-1] < values[0]
    assert output["direct_hessian"].shape == (20, 3, 3)
    if not joint:
        model.eval()
        with torch.inference_mode():
            result = model(data)["direct_hessian"]
        assert torch.isfinite(result).all()


def check_direct_hessian_saved_model(device, tmp_path, interaction_type, parity):
    model = small_model(
        torch.float64,
        device,
        interaction_type=interaction_type,
        Lmax=3,
        lmax=1,
        parity=parity,
    ).eval()
    data = GraphBatch.from_graphs([make_graph(2), make_graph(4)]).to(device).copy()
    data["positions"][2:] = data["positions"].new_tensor(
        [[0, 0, 0], [1.2, 0.1, 0.2], [0.2, 1.1, 0.1], [0.3, 0.2, 1.4]]
    )
    prepared = model.prepare_property_data(data)
    assert prepared is not data
    torch.testing.assert_close(
        prepared["direct_hessian_pair_index"], hessian_pair_indices(data["ptr"])
    )
    with patch.object(model, "get_target_property", return_value=["energy"]):
        prepared_energy = model.prepare_property_data(data)
        assert "direct_hessian_pair_index" not in prepared_energy
        assert prepared_energy["node_type"].dtype == torch.int64
    with patch.object(model, "lmp", True):
        prepared_lmp = model.prepare_property_data(data)
        assert "direct_hessian_pair_index" not in prepared_lmp
        assert prepared_lmp["node_type"].dtype == torch.int64
    assert "node_type" not in data
    core = model.readout_fn
    assert isinstance(core.pair_representation, PairRepresentation)
    assert core.pair_representation.irreps_out.lmax == 3
    assert core.direct_hessian_readout.edge_readout.irreps_hidden.lmax == 3
    assert core.direct_hessian_readout.irreps_out == o3.Irreps("0e + 1e + 2e")
    node_irreps = core.representation.irreps_outs[-1]
    assert {ir for _, ir in node_irreps} == {ir for _, ir in core.target_irreps}
    expected = {
        ir_out
        for _, ir_in in node_irreps
        for _, ir_sh in o3.Irreps.spherical_harmonics(1)
        for ir_out in ir_in * ir_sh
        if ir_out.l <= 3
        and (
            parity is True
            or ir_out.p == (-1) ** ir_out.l
            or (parity is None and ir_out == o3.Irrep("1e"))
        )
    }
    assert {ir for _, ir in core.pair_representation.irreps_out} == expected
    assert {
        ir for _, ir in core.direct_hessian_readout.edge_readout.irreps_hidden
    } == expected
    assert o3.Irrep("0o") not in expected
    assert o3.Irrep("3e") not in expected
    for interaction in core.pair_representation.interactions:
        assert interaction.irreps_sh == o3.Irreps.spherical_harmonics(1)
    assert (core.pair_representation.irreps_out.count(o3.Irrep("1e")) > 0) == (
        parity is not False
    )
    if parity is None:
        assert o3.Irrep("1e") in {ir for _, ir in node_irreps}
        assert {ir for ir in expected if ir.p != (-1) ** ir.l} == {o3.Irrep("1e")}
    assert not any(
        isinstance(module, PairRepresentation)
        for module in core.direct_hessian_readout.modules()
    )
    calls = []
    hooks = [
        module.register_forward_hook(
            lambda module, inputs, output, name=name: calls.append(name)
        )
        for name, module in (
            ("node", core.representation),
            ("edge", core.pair_representation),
            ("readout", core.direct_hessian_readout),
        )
    ]
    with torch.inference_mode():
        reference = model(data)["direct_hessian"]
    for hook in hooks:
        hook.remove()
    assert calls == ["node", "edge", "readout"]
    antisymmetric = reference - reference.transpose(-1, -2)
    if parity is False:
        torch.testing.assert_close(antisymmetric, torch.zeros_like(antisymmetric))
    else:
        assert antisymmetric.abs().max() > 1e-10
    if parity is None:
        prediction = model(data)["direct_hessian"]
        prediction.square().sum().backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(
            torch.isfinite(gradient).all() for gradient in gradients
        )
        assert any(gradient.abs().max() > 0 for gradient in gradients)
    assert "direct_hessian_pair_index" not in data
    assert "direct_hessian_edge_pairs" not in data
    path = tmp_path / "direct_hessian.pt"
    export_tace(model, str(path))
    for dtype in (torch.float32, torch.float64):
        loaded = load_tace(path, device=device, dtype=dtype).eval()
        values = deepcopy(data)
        with torch.inference_mode():
            actual = loaded(values)["direct_hessian"]
        assert actual.dtype == torch.float64
        torch.testing.assert_close(actual.double(), reference, atol=2e-5, rtol=2e-5)
    with torch.inference_mode():
        for sign in (1, -1):
            rotation = sign * o3.rand_matrix(dtype=torch.float64, device=device)
            rotated = dict(data, positions=data["positions"] @ rotation.T + 2.1)
            torch.testing.assert_close(
                model(rotated)["direct_hessian"],
                rotation @ reference @ rotation.T,
                atol=1e-8,
                rtol=1e-8,
            )


def check_direct_hessian_periodic(device, dtype, interaction_type):
    model = small_model(
        dtype,
        device,
        joint=True,
        hessian_cutoff=3.2,
        interaction_type=interaction_type,
    )
    head = model.readout_fn.direct_hessian_readout
    representation = model.readout_fn.pair_representation
    atoms = Atoms(
        "H2",
        positions=[[0.1, 0.2, 0.3], [1.4, 0.35, 0.2]],
        cell=[[2.5, 0, 0], [0.6, 2.8, 0], [0.3, 0.4, 3.0]],
        pbc=True,
    )

    def make_batch(structure):
        return (
            GraphBatch.from_graphs(
                [
                    from_atoms(
                        build_element_lookup([1]),
                        item,
                        4.0,
                        KeySpecification(),
                        ["energy", "forces", "direct_hessian"],
                        [],
                    )
                    for item in (structure, Atoms("H"))
                ]
            )
            .to(device)
            .copy()
        )

    data = make_batch(atoms)
    prepared = prepare_direct_hessian_inputs(data, representation.cutoff)
    pairs = prepared["direct_hessian_edge_pairs"]
    assert pairs.numel() > 2
    assert set(pairs.tolist()) == {1, 2}
    features = torch.randn(3, head.irreps_in.dim, dtype=dtype, device=device)
    fidelity = data["batch"].new_zeros(3)
    actual = direct_hessian_output(
        head,
        representation,
        features,
        data["positions"],
        data["ptr"],
        data["batch"],
        torch.zeros(data["positions"].shape[0], dtype=torch.long, device=device),
        fidelity,
        data["lattice"],
        data["pbc"],
    )
    expected = actual.new_zeros((5, 3, 3))
    expected[[0, 3, 4]] = head.to_cartesian(head.node_readout(features), fidelity)
    # Independently enumerate images, including multiple images of the same pair.
    shifts = torch.cartesian_prod(*[torch.arange(-3, 4, device=device)] * 3).double()
    for source, target in ((0, 1), (1, 0)):
        vectors = (
            data["positions"][target]
            - data["positions"][source]
            + shifts @ data["lattice"][0]
        )
        selected = torch.linalg.vector_norm(vectors, dim=-1) < representation.cutoff
        edge_shifts = shifts[selected]
        edge_index = (
            data["ptr"].new_tensor([[source], [target]]).expand(2, edge_shifts.size(0))
        )
        edge_feats = representation(
            features,
            torch.zeros(data["positions"].shape[0], dtype=torch.long, device=device),
            data["positions"],
            edge_index,
            edge_shifts,
            data["lattice"],
            data["batch"],
        )
        expected[source * 2 + target] = head.to_cartesian(
            head.edge_readout(edge_feats), fidelity[edge_index[0]]
        ).sum(0)
    expected = (expected + expected[[0, 2, 1, 3, 4]].transpose(-1, -2)) / 2
    torch.testing.assert_close(actual, expected)

    output = model(dict(data))
    assert output["direct_hessian"].shape == (5, 3, 3)
    blocks = output["direct_hessian"][:4].reshape(2, 2, 3, 3)
    torch.testing.assert_close(blocks.sum(dim=1), torch.zeros_like(blocks[:, 0]))
    assert not output["direct_hessian"][-1].any()
    assert all(
        key not in data
        for key in (
            "direct_hessian_pair_index",
            "direct_hessian_edge_pairs",
            "direct_hessian_edge_shifts",
        )
    )
    loss = sum(output[key].square().sum() for key in model.get_target_property())
    loss.backward()
    assert any(parameter.grad is not None for parameter in head.parameters())
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    model.eval()
    expected = model(dict(data))
    wrapped = atoms.copy()
    wrapped.positions[1] += atoms.cell[0] - 2 * atoms.cell[1]
    actual = model(make_batch(wrapped))
    for key in model.get_target_property():
        torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-5)
    for sign in (1, -1):
        rotation = sign * o3.rand_matrix(dtype=torch.float64, device=device)
        rotated = atoms.copy()
        rotated.positions = atoms.positions @ rotation.cpu().numpy().T
        rotated.set_cell(atoms.cell.array @ rotation.cpu().numpy().T)
        actual = model(make_batch(rotated))
        torch.testing.assert_close(
            actual["direct_hessian"],
            rotation @ expected["direct_hessian"] @ rotation.T,
            atol=2e-5,
            rtol=2e-5,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "source",
    [
        "xyz",
        "db",
        "xyz_directory",
        "xyz_glob",
        "lmdb_file",
        "mixed",
        "lmdb",
        "directory",
        "nested_directory",
        "glob",
    ],
)
def test_eval_property_scopes(device, dtype, source, tmp_path, monkeypatch, capsys):
    from tace.scripts import eval as eval_script

    targets = ["energy", "edge_forces", "direct_hessian"]
    model = small_model(dtype, device, joint=True).eval()
    model.reset_target_property(targets)
    structures = [
        Atoms("H3", positions=[[0, 0, 0], [0, 0, 1], [0, 0, 8]]),
        Atoms("H", positions=[[0, 0, 0]]),
        Atoms("H2", positions=[[0, 0, 0], [0, 1, 0]]),
    ]
    filename = tmp_path / "structures.xyz"
    cached_files = {}
    graph_input = source in {"lmdb", "directory", "nested_directory", "glob"}
    if not graph_input:
        if source in {"xyz_directory", "xyz_glob", "mixed"}:
            nested = tmp_path / "nested"
            nested.mkdir()
            write(tmp_path / "a.xyz", structures[:2])
            write(nested / "b.xyz", structures[2:])
            (nested / "notes.txt").write_text("Not a structure file.\n")
            if source == "mixed":
                shard = tmp_path / "unused.lmdb"
                shard.mkdir()
                (shard / "data.mdb").write_bytes(b"Not to be read as a structure.")
            filename = tmp_path / "**/*.xyz" if source == "xyz_glob" else tmp_path
        else:
            if source == "db":
                filename = tmp_path / "structures.db"
                with connect(filename) as db:
                    for atoms in structures:
                        db.write(atoms)
            elif source == "lmdb_file":
                filename = tmp_path / "structures.lmdb"
                filename.write_text("Not an ASE structure file.\n")
            else:
                write(filename, structures, format="extxyz")
    else:
        import lmdb

        from tace.dataset.io.store import encode_graph

        shards = [structures] if source == "lmdb" else [structures[:2], structures[2:]]
        for i, shard in enumerate(shards):
            path = tmp_path / f"test_shard{i:04d}.lmdb"
            if source == "nested_directory":
                path = tmp_path / str(i) / "nested" / path.name
                path.parent.mkdir(parents=True)
            env = lmdb.open(str(path), map_size=1 << 20)
            with env.begin(write=True) as txn:
                for j, atoms in enumerate(shard):
                    graph = from_atoms(
                        build_element_lookup([1, 8]),
                        atoms,
                        model.get_cutoff(),
                        KeySpecification(),
                        targets,
                        [],
                        neighborlist_backend="ase",
                    )
                    for name in targets:
                        graph[f"{name}_weight"].fill_(1)
                    txn.put(f"{j:09d}".encode(), encode_graph(graph))
            env.close()
            cached_files[path / "data.mdb"] = (path / "data.mdb").read_bytes()
        filename = (
            tmp_path
            if source in {"directory", "nested_directory"}
            else tmp_path
            / ("test_shard*.lmdb" if source == "glob" else "test_shard0000.lmdb")
        )

        def no_rebuild(*args, **kwargs):
            raise AssertionError(
                "Cached evaluation must not read structures or rebuild graphs"
            )

        monkeypatch.setattr(eval_script, "OnTheFlyGraphDataset", no_rebuild)
        monkeypatch.setattr(eval_script.ase.io, "read", no_rebuild)
    saved = []
    monkeypatch.setattr(eval_script, "load_tace", lambda *args, **kwargs: model)
    monkeypatch.setattr(
        eval_script.ase.io, "write", lambda path, atoms, **kwargs: saved.extend(atoms)
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "tace-eval",
            "-i",
            str(filename),
            "-m",
            "unused.pt",
            "-b",
            "2",
            "--device",
            device.type,
            "--dtype",
            str(dtype).split(".")[-1],
            "--nl_backend",
            "ase",
            "--test",
            "1" if graph_input else "0",
        ],
    )
    if source == "lmdb_file":
        with pytest.raises(ValueError, match="No readable structures found"):
            eval_script.main()
        return
    eval_script.main()
    if graph_input:
        output = capsys.readouterr().out
        assert "Evaluation Metrics" in output
        assert all(path.read_bytes() == value for path, value in cached_files.items())
    assert len(saved) == len(structures)
    for atoms, result in zip(structures, saved):
        graph = from_atoms(
            model.get_torch_element(),
            atoms,
            model.get_cutoff(),
            KeySpecification(),
            targets,
            [],
            training=False,
            neighborlist_backend="ase",
        )
        prediction = model(GraphBatch.from_graphs([graph]).to(device))
        for key in targets:
            actual = np.asarray(result.info[f"TACE_{key}"])
            expected = prediction[key].detach().cpu().numpy()
            assert actual.size == expected.size
            np.testing.assert_allclose(
                actual.ravel(), expected.ravel(), atol=2e-5, rtol=2e-5
            )
        assert result.info["TACE_direct_hessian"].shape == (len(atoms) ** 2, 3, 3)


@pytest.mark.parametrize("mlp_norm", ["layer_norm", "rms_norm"])
def test_hessian_products_training(device, mlp_norm):
    torch.manual_seed(43)
    samples = [make_graph(n, key="hessian") for n in (2, 3, 1)]
    batch = collate_graphs(samples, hvp_num_vectors=2).to(device)
    assert batch.hvp.shape == batch.hvp_directions.shape == (6, 3, 2)
    assert "hessian" not in batch and "hessian" in samples[0]
    torch.testing.assert_close(batch.hvp, batch.hvp_directions)
    assert not torch.equal(
        batch.hvp, collate_graphs(samples, hvp_num_vectors=2).to(device).hvp
    )
    model = small_model(DTYPE, device, joint=True, mlp_norm=mlp_norm).train()
    model.reset_target_property(["hessian"])
    actual = model(batch)
    assert actual["hessian"] is None
    reference = model(collate_graphs(samples).to(device))["hessian"]
    src, dst = hessian_pair_indices(batch.ptr)
    expected = torch.zeros_like(batch.hvp).index_add(
        0, src, reference @ batch.hvp_directions[dst]
    )
    torch.testing.assert_close(actual["hvp"], expected)
    fn = WeightedSumLoss([{"type": "mse_hvp_hessian", "num_vectors": 2}])
    loss = fn(actual, batch)
    sizes = batch.ptr.diff()[batch.batch]
    exact = ((expected - batch.hvp).square().sum((1, 2)) / sizes.square()).sum() / (
        9 * 2 * 3
    )
    torch.testing.assert_close(loss, exact)
    params = tuple(model.parameters())
    g, ref = [torch.autograd.grad(v, params, allow_unused=True) for v in (loss, exact)]
    assert any(t is not None and t.abs().sum() > 0 for t in g)
    torch.testing.assert_close(g, ref)
    metrics = SourceMetrics("train", [], ["hvp"]).to(device)
    metrics.update(actual, batch)
    assert "train/hvp_rmse" in metrics.compute()

    # Independent sign and third-derivative check using forces at displaced positions.
    finite = model(dict(batch, hvp_displacement=1e-5))
    for key in ("energy", "forces"):
        torch.testing.assert_close(finite[key], actual[key])
    fd = finite["hvp"]
    torch.testing.assert_close(actual["hvp"], fd, rtol=2e-4, atol=2e-7)
    fd_grad = torch.autograd.grad(fn({"hvp": fd}, batch), params, allow_unused=True)
    torch.testing.assert_close(g, fd_grad, rtol=3e-4, atol=1e-6)
    for invalid in (
        {"num_vectors": 0},
        {"displacement": -1},
        {"displacement": float("nan")},
    ):
        with pytest.raises(ValueError):
            WeightedSumLoss([{"type": "mse_hvp_hessian", **invalid}])
    pooled = WeightedSumLoss(
        [{"type": "mse_hvp_hessian", "num_vectors": 2, "reduction": "component"}]
    )
    mask = batch.batch != 1
    masked = dict(
        batch, hessian_weight=batch.hessian_weight.clone(), hvp=batch.hvp.clone()
    )
    masked["hessian_weight"][1] = 0
    masked["hvp"][~mask] = torch.nan
    torch.testing.assert_close(
        pooled(actual, masked),
        (expected[mask] - batch.hvp[mask]).square().sum() / (9 * 2 * (2**2 + 1)),
    )


@pytest.mark.parametrize("num_vectors,displacement", [(0, None), (2, None), (2, 1e-4)])
def test_mixed_hessian_batches(device, num_vectors, displacement):
    torch.manual_seed(19)
    model = small_model(DTYPE, device, joint=True, mlp_norm="layer_norm").train()
    model.reset_target_property(["energy", "forces", "stress", "hessian"])
    labeled = [make_graph(n, key="hessian") for n in (2, 3)]
    other = make_graph(4, labeled=False, key="hessian")
    key = "hvp" if num_vectors else "hessian"
    name = "mse_hvp_hessian" if num_vectors else "mse_hessian"
    objective = WeightedSumLoss(
        [{"type": name, **({"num_vectors": num_vectors} if num_vectors else {})}]
    )

    def evaluate(samples):
        torch.manual_seed(19)  # Compare the same random probes with and without replay.
        batch = collate_graphs(samples, hvp_num_vectors=num_vectors).to(device)
        if displacement:
            batch["hvp_displacement"] = displacement
        output = model(batch)
        loss = objective(output, batch)
        gradients = torch.autograd.grad(
            loss, tuple(model.parameters()), allow_unused=True
        )
        metric = SourceMetrics("train", [], [key]).to(device)
        metric.update(output, batch)
        return output[key], loss, gradients, metric.compute()

    expected = evaluate(labeled)
    sizes = []
    with model.readout_fn.register_forward_pre_hook(
        lambda _, args: sizes.append(len(args[0]["positions"]))
    ):
        actual = evaluate([other, labeled[0], other, labeled[1]])
    assert sizes == ([13, 10, 10] if displacement else [5, 8])
    torch.testing.assert_close(actual, expected)
    response, loss, gradients, metrics = evaluate([other])
    assert response.shape == (0, 3, num_vectors or 3)
    assert loss.item() == 0 and not metrics
    assert all(g is None or not g.any() for g in gradients)


@pytest.mark.parametrize(
    "num_vectors,displacement,objective",
    [
        (0, None, "WeightedSumLoss"),
        (2, None, "UncertaintyLoss"),
        (1, 0.003, "WeightedSumLoss"),
    ],
)
def test_extra_global_batch_matches_joint_gradients(
    device, num_vectors, displacement, objective
):
    from tace.dataset.dataloader import build_graph_dataloader
    from tace.dataset.sources import SourceDataset
    from tace.lightning.model import LightningWrapperModel

    torch.manual_seed(27)
    properties = ["energy", "forces", "stress", "hessian"]
    model = small_model(DTYPE, device, joint=True, mlp_norm="layer_norm")
    model.reset_target_property(properties)
    cfg = {
        "model": {"config": {}},
        "dataset": {"sources": {"main": {"train": "a"}, "extra": {"train": "b"}}},
        "loss": {
            "_target_": f"tace.training.loss.{objective}",
            "terms": [
                {"type": "mae_per_atom_energy", "weight": 0.7},
                {"type": "l2mae_forces"},
                {"type": "mae_voigt_stress", "weight": 0.3},
                {
                    "type": "mse_hvp_hessian",
                    "weight": 2.0,
                    "num_vectors": num_vectors,
                    "displacement": displacement,
                }
                if num_vectors
                else {"type": "mse_hessian", "weight": 2.0},
            ],
        },
    }
    module = LightningWrapperModel(cfg, model, properties, [], None).to(device).train()

    def graph(n, extra):
        sample = make_graph(n, labeled=extra, key="hessian")
        sample.update(
            lattice=torch.eye(3, dtype=DTYPE)[None] * 12,
            pbc=torch.ones(1, 3, dtype=torch.bool),
            energy=torch.tensor([0.0 if extra else -1.0], dtype=DTYPE),
            energy_weight=torch.tensor([float(not extra)]),
            forces=torch.zeros(n, 3, dtype=DTYPE),
            forces_weight=torch.tensor([1.0 if extra else 0.5]),
            stress=torch.zeros(1, 3, 3, dtype=DTYPE),
            stress_weight=torch.tensor([float(extra or n == 2)]),
        )
        return sample

    # PFT supplies zero F/S and Hessians, but no energy. Replay has no Hessians.
    dataset = SourceDataset(
        [[graph(2, False), graph(3, False)] * 256, [graph(3, True)] * 6], [512, 0]
    )
    dataset.extra_global_batch = {1: 6}
    loader = build_graph_dataloader(
        {"_target_": "tace.dataset.dataloader.GraphDataLoader", "global_batch": 512},
        dataset,
        training=True,
        hvp_num_vectors=num_vectors,
    )
    assert len(loader) == 1
    torch.manual_seed(11)
    joint = collate_graphs(dataset[list(range(518))], hvp_num_vectors=num_vectors).to(
        device
    )
    predictions, reference = module._process_batch(joint)
    metrics = deepcopy(module.train_metrics)
    metrics.update(predictions, joint)
    params = tuple(p for p in module.parameters() if p.requires_grad)
    gradients = torch.autograd.grad(reference, params, allow_unused=True)

    torch.manual_seed(11)
    batches = next(iter(loader))
    assert [b.num_graphs for b in batches] == [512, 6]
    actual, size = module.split_training_loss(batches)
    assert size == 518
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(module.train_metrics.compute(), metrics.compute())
    actual.backward()
    torch.testing.assert_close(tuple(p.grad for p in params), gradients)


@pytest.mark.parametrize("loss_cls", [WeightedSumLoss, UncertaintyLoss])
def test_full_hessian_evaluation_separates_labels(device, loss_cls):
    from tace.dataset.dataloader import evaluation_batches
    from tace.training.loss.weighted_sum import evaluate_hessian

    model = small_model(DTYPE, device, joint=True, mlp_norm="layer_norm").eval()
    model.reset_target_property(["hessian"])
    samples = []
    for i, n in enumerate((3, 4, 2, 3)):
        sample = make_graph(n, labeled=i != 1, key="hessian")
        sample["source_idx"] = torch.tensor([i % 2])
        sample["energy"] = torch.tensor([0.6 * n], dtype=DTYPE)
        sample["energy_weight"] = torch.tensor([float(i != 2)], dtype=DTYPE)
        samples.append(sample)
    samples[1].pop("hessian")
    samples[1].pop("hessian_weight")
    properties = ["energy", "hessian"]
    dense = loss_cls(
        [{"type": "mse_energy", "weight": 0.5}, {"type": "mse_hessian", "weight": 1.5}]
    ).to(device)
    projected = loss_cls(
        [
            {"type": "mse_energy", "weight": 0.5},
            {
                "type": "mse_hvp_hessian",
                "weight": 1.5,
                "num_vectors": 2,
                "displacement": 0.01,
            },
        ],
    ).to(device)
    ref = SourceMetrics("val", ["a", "b"], properties, ["joint"] * 2).to(device)
    actual = deepcopy(ref)
    batch = collate_graphs(samples, hvp_num_vectors=0).to(device)
    pred = model(batch)
    ref.update(pred, batch)
    seen = []
    with model.readout_fn.register_forward_pre_hook(
        lambda _, args: seen.append(len(args[0]["positions"]))
    ):
        loss, size = evaluate_hessian(
            model, evaluation_batches(samples), projected, actual
        )
    assert seen == [4, 2, 6]
    assert size == len(samples)
    torch.testing.assert_close(loss, dense(pred, batch))
    torch.testing.assert_close(actual.compute(), ref.compute())
    assert not loss.requires_grad


def test_eval_mixed_hessian_order(monkeypatch):
    from argparse import Namespace

    from tace.scripts import eval as script

    model = small_model(DTYPE, "cpu", joint=True).eval()
    model.reset_target_property(["hessian"])
    monkeypatch.setattr(script, "load_tace", lambda *a, **kw: model)
    sizes = [4, 3, 2, 5]
    graphs = [make_graph(n, labeled=n % 2 == 0, key="hessian") for n in sizes]
    args = Namespace(
        model=None,
        device="cpu",
        dtype="float64",
        ema=False,
        scalar_descriptor=False,
        test=1,
    )
    frames, meter = script.evaluate(
        args, torch.device("cpu"), graphs, graph_input=True, batch_size=3
    )
    assert [len(frame) for frame in frames] == sizes
    assert ["TACE_hessian" in frame.info for frame in frames] == [
        True,
        False,
        True,
        False,
    ]
    for key, pairs in (
        ("hessian", 20),
        ("diagonal_hessian", 6),
        ("off_diagonal_hessian", 14),
    ):
        assert meter.moments[meter.keys.index(key), 0, 2] == 9 * pairs


def test_hessian(device, tmp_path):
    assert PROPERTIES["hessian"]["shape"] == PROPERTIES["direct_hessian"]["shape"]
    assert (
        PROPERTIES["hessian"]["default_value_fn"]
        is PROPERTIES["direct_hessian"]["default_value_fn"]
    )
    for dtype in (torch.float32, torch.float64):
        for n in (1, 2, 3, 4):
            check_hessian_layouts(n, dtype, device)
    for shape in ((2, 3, 2, 3), (4, 9), (2, 2, 9), (2, 3)):
        check_hessian_invalid_shape(shape)
    check_hessian_data_roundtrip(tmp_path, "hessian")
    check_hessian_batch("hessian")
    check_hessian_invalid_labels("hessian")

    for dtype in (torch.float32, torch.float64):
        data = (
            GraphBatch.from_graphs([make_graph(n, key="hessian") for n in (2, 3)])
            .to(device)
            .copy()
        )
        model = small_model(dtype, device, joint=True).eval()
        model.reset_target_property(["energy", "forces", "hessian"])
        actual = model(dict(data))["hessian"]
        assert actual.shape == data["hessian"].shape == (13, 3, 3)
        assert (
            actual.dtype == torch.float64 and actual.device == data["positions"].device
        )

        model.reset_target_property(["energy"])
        reference = torch.autograd.functional.hessian(
            lambda positions: model(dict(data, positions=positions))["energy"].sum(),
            data["positions"],
        ).permute(0, 2, 1, 3)
        source, target = hessian_pair_indices(data["ptr"])
        # Both Hessians use FP64 geometry, but differentiate at the model precision.
        tol = {"rtol": 2e-6, "atol": 1e-6} if dtype == torch.float32 else {}
        torch.testing.assert_close(actual, reference[source, target], **tol)
        assert not reference[:2, 2:].any()

        for name in ("mse", "mae", "l2mae", "huber"):
            for reduction in ("structure", "component"):
                labels = dict(
                    data,
                    direct_hessian=data["hessian"],
                    direct_hessian_weight=data["hessian_weight"],
                )
                prediction = {"hessian": actual, "direct_hessian": actual}
                torch.testing.assert_close(
                    hessian_loss(prediction, labels, "hessian", name, reduction),
                    hessian_loss(prediction, labels, "direct_hessian", name, reduction),
                )


@pytest.mark.parametrize("interaction_type", ["cgtp", "o2"])
def test_direct_hessian(device, tmp_path, interaction_type):
    check_hessian_data_roundtrip(tmp_path, "direct_hessian")
    check_hessian_batch("direct_hessian")
    check_hessian_invalid_labels("direct_hessian")
    check_direct_hessian_missing_uncertainty(device)
    for reduction in ("structure", "component"):
        for loss in ("mse", "mae", "l2mae", "huber"):
            check_direct_hessian_loss(device, loss, reduction)
        check_direct_hessian_l2mae_weights(device, reduction)
    for delta in (0.01, 0.5):
        check_direct_hessian_huber_threshold(device, delta)
    check_direct_hessian_readout_symmetries(device, interaction_type)
    check_direct_hessian_node_edge_readouts(device, interaction_type)
    for dtype in (torch.float32, torch.float64):
        check_direct_hessian_periodic(device, dtype, interaction_type)
        for joint in (False, True):
            for loss in ("mse", "l2mae", "huber"):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(0)
                    check_direct_hessian_training(
                        device, dtype, joint, loss, interaction_type
                    )
    for parity in (False, True, None):
        check_direct_hessian_saved_model(device, tmp_path, interaction_type, parity)


@pytest.fixture
def small_system(double_precision):
    from tace.models.spherical.default import DEFAULT_MODEL_CONFIG

    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=2,
        num_channel=3,
        Lmax=1,
        lmax=1,
        mmax=1,
        cutoff=4.0,
        statistics=[
            dict(atomic_numbers=[1], atomic_energy={1: 0.0}, avg_num_neighbors=2.0)
        ],
    )
    config["radial_basis"]["hidden"] = [4]
    config["readout_emlp"]["hidden"] = [4]
    config["scale_shift"]["enable"] = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = dict(
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.3, 0.2], [0.4, 1.1, -0.2]]),
        lattice=4.0 * torch.eye(3).unsqueeze(0),
        node_type=torch.zeros(3, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]]),
        edge_shifts=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        batch=torch.zeros(3, dtype=torch.long),
        ptr=torch.tensor([0, 3]),
        fidelity_idx=torch.zeros(1, dtype=torch.long),
        pbc=torch.ones(1, 3, dtype=torch.bool),
    )
    return config, {key: value.to(device) for key, value in data.items()}


@pytest.mark.parametrize("all_layers", [False, True])
def test_vector_readouts(small_system, all_layers):
    from tace.models.adapter import TensorModel
    from tace.models.spherical.tace import SphericalTACE

    config, data = small_system
    config["target_property"] = ["energy", "direct_forces"]
    config["readout_emlp"]["use_alllayer"] = all_layers
    data["forces"] = torch.randn_like(data["positions"])
    model = TensorModel(SphericalTACE(**config)).to(data["positions"].device).train()
    output = model(data)["direct_forces"]
    assert output.shape == data["positions"].shape
    assert torch.isfinite(output).all()
    output.square().sum().backward()
    head = model.readout_fn.direct_forces_readouts
    gradients = [p.grad for p in head.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    model.eval()
    data.pop("forces")
    with torch.no_grad():
        output = model(data)
    assert torch.isfinite(output["direct_forces"]).all()


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("empty_edges", [False, True])
def test_edge_forces_match_position_derivatives(small_system, training, empty_edges):
    from tace.models.adapter import TensorModel
    from tace.models.spherical.tace import SphericalTACE
    from tace.models.utils import compute_forces_stress_from_edge_forces

    config, data = small_system
    if empty_edges:
        data["edge_index"] = data["edge_index"][:, :0]
        data["edge_shifts"] = data["edge_shifts"][:0]
    config["target_property"] = ["energy", "forces", "stress"]
    model = (
        TensorModel(SphericalTACE(**config))
        .to(data["positions"].device)
        .train(training)
    )
    reference = model({key: value.clone() for key, value in data.items()})
    model.reset_target_property(["energy", "edge_forces"])
    edge_data = {key: value.clone() for key, value in data.items()}
    graph = model.prepare_graph(edge_data)
    assert graph.edge_vector.requires_grad
    assert not edge_data["positions"].requires_grad
    output = model(edge_data)
    forces, stress = compute_forces_stress_from_edge_forces(
        output["edge_forces"],
        graph.edge_vector,
        data["edge_index"],
        data["batch"],
        data["lattice"],
        data["pbc"],
    )
    torch.testing.assert_close(output["energy"], reference["energy"])
    torch.testing.assert_close(forces, reference["forces"], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(stress, reference["stress"], atol=1e-10, rtol=1e-10)
    if training and not empty_edges:
        parameters = tuple(model.parameters())
        actual = torch.autograd.grad(
            forces.square().sum() + stress.square().sum(), parameters, allow_unused=True
        )
        expected = torch.autograd.grad(
            reference["forces"].square().sum() + reference["stress"].square().sum(),
            parameters,
            allow_unused=True,
        )
        for value, ref in zip(actual, expected):
            assert (value is None) == (ref is None)
            if value is not None:
                torch.testing.assert_close(value, ref, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("num_graphs", [1, 2])
def test_periodic_graph_derivatives(num_graphs):
    from tace.models.adapter import TensorModel

    torch.manual_seed(71)
    positions = torch.randn(3 * num_graphs, 3, dtype=DTYPE, requires_grad=True)
    lattice = torch.randn(num_graphs, 3, 3, dtype=DTYPE, requires_grad=True)
    edges = torch.cat(
        [torch.tensor([[0, 1, 2, 1], [2, 0, 1, 2]]) + 3 * i for i in range(num_graphs)],
        dim=1,
    )
    data = dict(
        positions=positions,
        lattice=lattice,
        node_type=torch.zeros(3 * num_graphs, dtype=torch.long),
        edge_index=edges,
        edge_shifts=torch.randint(-1, 2, (edges.size(1), 3)).to(DTYPE),
        batch=torch.arange(num_graphs).repeat_interleave(3),
        ptr=torch.arange(num_graphs + 1) * 3,
        fidelity_idx=torch.zeros(num_graphs, dtype=torch.long),
    )
    model = Mock(
        lmp=False,
        readout_fn=torch.nn.Module(),
        flags=Mock(compute_virials=True, compute_stress=True),
    )
    model.get_target_property.return_value = ["energy", "forces", "stress"]
    graph = TensorModel.prepare_graph(model, data)
    torch.testing.assert_close(graph.node_type, data["node_type"])
    source, target = edges
    reference = (
        data["positions"][target]
        - data["positions"][source]
        + torch.einsum(
            "ni,nij->nj", data["edge_shifts"], data["lattice"][data["batch"][source]]
        )
    )
    torch.testing.assert_close(graph.edge_vector, reference)
    inputs = positions, lattice, graph.displacement
    actual, expected = graph.edge_vector.sin(), reference.sin()
    for _ in range(3):
        seed = torch.randn_like(actual)
        derivatives = [
            torch.autograd.grad(
                (value * seed).sum(), inputs, create_graph=True, retain_graph=True
            )
            for value in (actual, expected)
        ]
        actual, expected = [
            torch.cat([g.flatten() for g in grads]) for grads in derivatives
        ]
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
