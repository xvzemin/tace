"""Atomic structure readers, data splits and source lifetimes."""

import math
import multiprocessing
import pickle
import sqlite3

import lmdb
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.db import connect
from ase.io import write

from tace.dataset.build import create_graphs
from tace.dataset.dataloader import GraphDataLoader
from tace.dataset.graph import from_atoms
from tace.dataset.io.cache import (
    ARRAY_CODEC,
)
from tace.dataset.io.read import (
    ASEDatabaseSource,
    ASEFileSource,
    BoundSource,
    ConcatSource,
    RecordSource,
    read_all_files,
)
from tace.dataset.io.records import record_from_atoms
from tace.dataset.io.store import write_records
from tace.dataset.quantity import KeySpecification
from tace.dataset.split import IndexedSource
from tace.lightning.datamodule import build_datamodule

from .testing import file_digest, reader_keys, write_reader_database


@pytest.mark.parametrize("storage", ["memory", "lmdb", "on_the_fly"])
def test_named_sources_archives_and_augmentation(tmp_path, storage, capsys, caplog):
    import tarfile
    import zipfile

    from tace.training.metrics import SourceMetrics

    bulk = Atoms("HH", positions=[[0, 0, 0], [1, 0, 0]], cell=[8] * 3, pbc=True)
    bulk.calc = SinglePointCalculator(
        bulk, energy=-3.0, forces=np.ones((2, 3)), stress=np.ones(6)
    )
    molecule = Atoms(
        "H2",
        positions=bulk.positions,
        info={
            "ref": -5.0,
            "energy": 9.0,
            "stress": np.ones(6),
            "charge": -1,
            "spin": 2,
        },
    )
    molecule.arrays["grad"] = np.ones((2, 3))
    structures = tmp_path / "structures"
    structures.mkdir()
    write(tmp_path / "bulk.xyz", bulk)
    write(tmp_path / "pair.xyz", molecule)
    with tarfile.open(structures / "bulk.tar.gz", "w:gz") as tar:
        tar.add(tmp_path / "bulk.xyz", arcname="../../escaped.xyz")
        tar.add(tmp_path / "bulk.xyz", arcname="second.xyz")
    with zipfile.ZipFile(tmp_path / "molecules.zip", "w") as archive:
        archive.write(tmp_path / "pair.xyz", "train/nested/pair.xyz")
        archive.write(tmp_path / "bulk.xyz", "training/other.xyz")
        archive.write(tmp_path / "pair.xyz", "val/pair.xyz")
    dl = {"_target_": "tace.dataset.dataloader.GraphDataLoader", "global_batch": 18}
    sources = {
        "bulk": {
            "train": structures,
            "valid": tmp_path / "bulk.xyz",
            "test": tmp_path / "bulk.xyz",
            "repeats": 2,
            "fidelity": "solid",
        },
        "mol": {
            "train": tmp_path / "molecules.zip/train",
            "valid": tmp_path / "molecules.zip/val",
            "shard_dirs": [str(tmp_path / "extra")],
            "test": tmp_path / "pair.xyz",
            "repeats": 2,
            "keys": {
                "energy": "ref",
                "forces": "grad",
            },
            "diatoms": tmp_path / "pair.xyz",
            "diatoms_repeats": 3,
        },
    }
    cfg = {
        "dataset": {
            "storage_mode": storage,
            "neighborlist_backend": "ase",
            "sources": sources,
            "isolated_atoms": {"solid": {"repeats": 4}, "mol": 1},
            "shard_dirs": [str(tmp_path / "graphs")],
            **{f"{k}_dataloader": dl for k in ("train", "valid", "test")},
        },
        "model": {
            "config": {
                "cutoff": 3.0,
                "atomic_numbers": list(range(1, 119)),
                "fidelity": [
                    {"name": "mol", "atomic_numbers": [1], "atomic_energy": {1: -2.0}},
                    {
                        "name": "solid",
                        "atomic_numbers": [1],
                        "atomic_energy": {1: -1.0},
                    },
                ],
            }
        },
    }
    props = ["energy", "forces", "stress"]
    dm = build_datamodule(cfg, None, props, [])
    dm.setup()
    if storage == "lmdb":
        for name, directory in (("mol", "extra"), ("bulk", "graphs")):
            split = dm.splits["train"][name]
            assert split.directories[0].parent == tmp_path / directory / name
            assert (tmp_path / directory / "records").is_dir()
    if storage != "on_the_fly":
        lines = capsys.readouterr().err.split("\n")
        for name in ("bulk", "mol"):
            assert sum(f"train/{name} graphs:" in line for line in lines) == 1
        assert "Reading " not in caplog.text
    assert not (tmp_path / "escaped.xyz").exists()
    b = next(iter(dm.train_dataloader()))
    assert b.source_idx.bincount().tolist() == [4, 2, 6, 4, 2]
    assert b.fidelity_idx.tolist() == [1] * 4 + [0] * 8 + [1] * 4 + [0] * 2
    assert b.energy.tolist() == [-3.0] * 4 + [-5.0] * 8 + [-1.0] * 4 + [-2.0] * 2
    assert b.total_charge.tolist() == [0] * 4 + [-1] * 8 + [0] * 6
    assert b.total_spin.tolist() == [0] * 4 + [2] * 8 + [0] * 6
    assert b.total_spin_weight.tolist() == [0] * 4 + [1] * 8 + [0] * 6
    assert b.stress_weight.tolist() == [1.0] * 4 + [0.0] * 8 + [1.0] * 4 + [0.0] * 2
    assert b.pbc[-6:-2].all() and not b.pbc[-2:].any()
    assert torch.equal(b.lattice[-1], 20 * torch.eye(3))
    assert not b.stress[-6:].any()
    assert not b.forces[-6:].any()
    assert len(dm.train_dataset) == 3
    for loader in (dm.val_dataloader(), dm.test_dataloader()):
        batch = next(iter(loader))
        assert batch.source_idx.tolist() == [0, 1]
        assert batch.fidelity_idx.tolist() == [1, 0]
        assert batch.total_charge.tolist() == [0, -1]
        assert batch.total_spin.tolist() == [0, 2]
        assert (
            batch.total_charge_weight.tolist()
            == batch.total_spin_weight.tolist()
            == [0, 1]
        )
        metrics = SourceMetrics("val", ["bulk", "mol"], props)
        batch.forces_weight.mul_(2)
        metrics.update({p: batch[p] + 1 for p in props}, batch)
        values = metrics.compute()
        assert "val/mol/stress_mae" not in values
        assert values["val/bulk/stress_mae"] == values["val/stress_mae"] == 1000
        assert values["val/mol/forces_mae"] == 1000
        assert values["val/mol/energy_per_atom_rmse"] == 500

    if storage == "memory":
        cfg["dataset"]["filter"] = {"enabled": True, "max_atoms": 1}
        filtered = build_datamodule(cfg, None, props, [])
        filtered.setup()
        b = next(iter(filtered.train_dataloader()))
        assert b.source_idx.bincount().tolist() == [0, 0, 6, 4, 2]
        cfg["model"]["config"]["fidelity"][0].update(
            atomic_numbers=[8], atomic_energy={8: -3.0}
        )
        with pytest.raises(ValueError, match=r"train/mol: elements outside mol"):
            build_datamodule(cfg, None, props, []).setup("fit")


def test_archive_prefetch_cleanup(tmp_path):
    import tarfile
    from contextlib import closing

    from tace.dataset.build import graph_inputs

    archive = tmp_path / "inputs.tar.gz"
    path = tmp_path / "structure.xyz"
    with tarfile.open(archive, "w:gz") as tar:
        for species in ("H", "He", "Li"):
            write(path, Atoms(species))
            tar.add(path, arcname=path.name)
    staging = tmp_path / "staging"
    source = read_all_files(
        archive, [], KeySpecification(), record_cache_dir=staging, stream=True
    )
    with closing(graph_inputs(source)) as inputs:
        data, count, _ = next(inputs)
        assert count == 1
        assert data.get_record(0).numbers.tolist() == [1]
    assert not list(staging.iterdir())


def test_reader_aliases_preserve_explicit_fields_and_validate_scope():
    from ase.calculators.singlepoint import SinglePointCalculator

    from tace.dataset.graph import read_properties
    from tace.dataset.io.read import check_keys

    atoms = Atoms("H2", cell=[4, 4, 4], pbc=True)
    atoms.set_initial_magnetic_moments([1.0, -1.0])
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=3.0,
        forces=np.zeros((2, 3)),
        magmom=2.0,
        stresses=np.arange(12.0).reshape(2, 6),
    )
    atoms.info["reference_energy"] = 7.0
    # Real database producers put per-atom fields in info or row.data too.
    atoms.info["reference_forces"] = np.ones((2, 3))
    keys = KeySpecification()
    keys["energy"] = "reference_energy"
    keys["forces"] = "reference_forces"
    names = [
        "energy",
        "forces",
        "initial_collinear_magmoms",
        "total_collinear_magmom",
        "atomic_stresses",
    ]
    check_keys([atoms], names, keys)
    assert atoms.info["reference_energy"] == 7.0
    values = read_properties(atoms, keys, names, periodic_cell=True)
    assert values["energy"].item() == 7.0
    assert values["forces"].tolist() == [[1.0] * 3] * 2
    assert values["initial_collinear_magmoms"].tolist() == [1.0, -1.0]
    assert values["total_collinear_magmom"].item() == 2.0
    assert values["atomic_stresses"].shape == (2, 3, 3)
    assert values["atomic_stresses"][0].tolist() == [
        [0.0, 5.0, 4.0],
        [5.0, 1.0, 3.0],
        [4.0, 3.0, 2.0],
    ]
    atoms.arrays["reference_forces"] = np.zeros((1, 3))
    with pytest.raises(RuntimeError, match="per-atom property requires 2 entries"):
        read_properties(atoms, keys, ["forces"], periodic_cell=True)


@pytest.mark.parametrize("value", [-1, np.nan, [1.0, 2.0]])
def test_reader_rejects_invalid_weights(value):
    from tace.dataset.graph import read_properties

    atoms = Atoms("H")
    atoms.info.update(energy=1.0, energy_weight=value)
    with pytest.raises(RuntimeError, match="energy_weight"):
        read_properties(atoms, KeySpecification(), ["energy"], False)


@pytest.mark.parametrize("value", [-1, True, 1.5, np.nan])
def test_graph_rejects_invalid_fidelity(value):
    atoms = Atoms("H", info={"fidelity_idx": value})
    with pytest.raises(ValueError, match="fidelity_idx"):
        from_atoms(
            None,
            atoms,
            2.0,
            KeySpecification(),
            [],
            [],
            neighborlist_backend="ase",
        )


def test_graph_state_keys():
    atoms = Atoms("He", info={"total_charge": -1, "charge": 2, "spin": 1})
    atoms.arrays["total_spin"] = np.array([7])

    def graph(**keys):
        return from_atoms(
            None, atoms, 2.0, KeySpecification(keys), [], [], neighborlist_backend="ase"
        )

    default = graph()
    assert default.total_charge.item() == -1
    assert default.total_spin.item() == 1
    mapped = graph(total_charge="charge", total_spin=None)
    assert mapped.total_charge.item() == 2
    assert mapped.total_spin.item() == mapped.total_spin_weight.item() == 0


def test_property_dependencies_are_transitive(monkeypatch):
    from tace.dataset.quantity import PROPERTIES, get_need_property

    monkeypatch.setitem(PROPERTIES["energy"], "must_be_with", ["total_charge"])
    assert get_need_property(["hessian"], [], True) == [
        "total_charge",
        "energy",
        "forces",
        "hessian",
    ]


def test_validation_choices_and_split_identity(tmp_path):
    filename = tmp_path / "structures.db"
    write_reader_database(filename)
    source = {"train": filename}
    data = {
        "sources": {"single": source},
        "keys": reader_keys(),
        "storage_mode": "on_the_fly",
        "neighborlist_backend": "ase",
    }
    cfg = {"model": {"config": {"cutoff": 2.0}}, "dataset": data}

    def build():
        return build_datamodule(cfg, None, ["energy"], [])

    module = build()
    assert not module.splits["valid"]
    source["valid_ratio"] = 0.5
    auto = build()
    train = auto.splits["train"]["single"].read(auto)
    valid = auto.splits["valid"]["single"].read(auto)
    assert sorted([*train.indices, *valid.indices]) == list(range(4))
    assert not np.intersect1d(train.indices, valid.indices).size
    train.close()
    valid.close()
    data["split_seed"] = 22
    assert (
        build().splits["train"]["single"].identity
        != auto.splits["train"]["single"].identity
    )
    source["valid_index"] = tmp_path / "valid.index"
    with pytest.raises(ValueError, match="choose one"):
        build()
    del source["valid_ratio"]
    source["train_index"] = tmp_path / "train.index"
    source["train_index"].write_text("0\n1\n")
    source["valid_index"].write_text("1\n2\n")
    module = build()
    with pytest.raises(ValueError, match="overlap"):
        module.splits["train"]["single"].read(module)
    source["valid_index"].write_text("3\n2\n")
    module = build()
    valid = module.splits["valid"]["single"].read(module)
    assert [len(record) for record in valid.get_records([0, 1])] == [3, 2]
    valid.close()


@pytest.mark.parametrize("mode", ["memory", "lmdb", "on_the_fly"])
def test_fit_defers_test_sources_until_test_stage(tmp_path, mode):
    from tace.lightning.datamodule import build_datamodule

    filename = tmp_path / "structures.db"
    write_reader_database(filename)
    missing = tmp_path / "missing-test.db"
    cfg = {
        "model": {"config": {"cutoff": 2.0}},
        "dataset": {
            "sources": {"s": {"train": str(filename), "test": str(missing)}},
            "keys": reader_keys(),
            "reader": "ase_db",
            "storage_mode": mode,
            "neighborlist_backend": "ase",
            "shard_dirs": [str(tmp_path / "cache")],
        },
    }
    module = build_datamodule(cfg, None, ["energy"], [])
    module.setup("fit")
    assert len(module.train_dataset) == 4
    assert module.test_dataset is None
    with pytest.raises(FileNotFoundError, match="missing-test.db"):
        module.setup("test")
    if hasattr(module.train_dataset, "close"):
        module.train_dataset.close()

    # A test-only setup also must not open an irrelevant training source.
    empty_training_directory = tmp_path / "unused-training-directory"
    empty_training_directory.mkdir()
    cfg["dataset"]["sources"]["s"].update(
        train=str(empty_training_directory), test=str(filename)
    )
    test_only = build_datamodule(cfg, None, ["energy"], [])
    test_only.setup("test")
    assert test_only.train_dataset is None
    assert len(test_only.test_dataset) == 4
    if hasattr(test_only.test_dataset, "close"):
        test_only.test_dataset.close()


@pytest.mark.parametrize("suffix,reader", [("db", "ase_db"), ("aselmdb", "aselmdb")])
def test_database_readers_are_lazy_readonly_and_batched(
    tmp_path, monkeypatch, suffix, reader
):
    from ase.db.row import AtomsRow

    from tace.dataset.io.read import read_all_files

    if suffix == "aselmdb":
        pytest.importorskip("ase_db_backends.aselmdb")
    path = tmp_path / f"structures.{suffix}"
    write_reader_database(path)
    before = file_digest(path)

    def no_atoms(*args, **kwargs):
        raise AssertionError("Record reads must not materialize ASE Atoms")

    monkeypatch.setattr(AtomsRow, "toatoms", no_atoms)
    source = read_all_files(
        path,
        ["energy", "forces"],
        reader_keys(),
        [],
        reader=reader,
        fidelity_idx=2,
    )
    assert not isinstance(source, list)
    assert len(source) == 4
    records = source.get_records([3, 0, 3])
    assert [len(record) for record in records] == [3, 2, 3]
    assert [record.info["fidelity_idx"] for record in records] == [2, 2, 2]
    assert records[0].data["reference_energy"] == -4.0
    assert file_digest(path) == before
    restored = pickle.loads(pickle.dumps(source))
    assert len(restored.get_record(-1)) == 3


def test_generic_ase_raw_cache_and_mixed_directory(tmp_path, monkeypatch):
    from ase.io import write

    from tace.dataset.io.read import read_all_files

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    filename = source_dir / "structures.cif"
    write(filename, [Atoms("Si", cell=[4, 4, 4], pbc=True)] * 2)
    source = read_all_files(
        source_dir,
        [],
        reader_keys(),
        [],
        record_cache_dir=tmp_path / "cache",
    )
    assert len(source) == 2
    assert source.get_record(0).info["spacegroup"].no == 1

    def no_decode(*args, **kwargs):
        raise AssertionError("Warm raw cache must not decode the original file")

    with monkeypatch.context() as patch:
        patch.setattr("ase.io.iread", no_decode)
        warm = read_all_files(
            source_dir,
            [],
            reader_keys(),
            [],
            record_cache_dir=tmp_path / "cache",
        )
        assert len(warm.get_records([1, 0, 1])) == 3
    write(source_dir / "z-atoms.xyz", Atoms("He"))
    mixed = read_all_files(
        source_dir, [], reader_keys(), record_cache_dir=tmp_path / "cache"
    )
    assert len(mixed) == 3
    assert mixed.get_record(2).numbers.tolist() == [2]
    source.close()
    warm.close()
    mixed.close()


def test_mixed_paths_and_explicit_property_selection(tmp_path):
    from tace.dataset.io.read import discover_sources
    from tace.dataset.io.records import resolve_property

    db = tmp_path / "z.db"
    write_reader_database(db)
    xyz = tmp_path / "a.xyz"
    write(xyz, Atoms("He"))
    paths = [db, xyz, tmp_path]
    data = read_all_files(paths, [], KeySpecification(), fidelity_idx=0)
    assert len(data) == 5
    assert data.get_record(0).numbers.tolist() == [2]
    assert data.get_record(4).info["fidelity_idx"] == 0
    data.close()
    with pytest.raises(ValueError, match="path"):
        discover_sources({"path": str(xyz)})
    with pytest.raises(ValueError, match="reader"):
        discover_sources(paths, ["ase_db", "ase"])

    atoms = Atoms("H")
    atoms.calc = SinglePointCalculator(atoms, energy=1.0)
    record = record_from_atoms(atoms)
    assert resolve_property(record, "energy", KeySpecification()) == 1.0
    for key in (None, "absent"):
        assert resolve_property(record, "energy", KeySpecification(energy=key)) is None


def test_storage_modes_cold_statistics_and_warm_training(tmp_path, monkeypatch):
    from tace.dataset.statistics import compute_statistics, prepare_atomic_energies
    from tace.lightning.datamodule import build_datamodule

    pytest.importorskip("ase_db_backends.aselmdb")
    monkeypatch.chdir(tmp_path)
    filename = tmp_path / "structures.aselmdb"
    atoms_list = write_reader_database(filename)
    keys = reader_keys()
    cfg = {
        "misc": {"device": "cpu"},
        "model": {
            "config": {
                "cutoff": 2.0,
                "fidelity": [{"name": "DFT", "atomic_energy": None}],
            }
        },
        "dataset": {
            "reader": "aselmdb",
            "sources": {"s": {"train": str(filename)}},
            "keys": keys,
            "shard_dirs": [str(tmp_path / "cache")],
            "neighborlist_backend": "ase",
            "graph_batch_size": 2,
            "graph_workers": 1,
            "train_dataloader": {
                "_target_": "tace.dataset.dataloader.GraphDataLoader",
                "global_batch": 2,
                "shuffle": False,
                "num_workers": 0,
            },
            "statistics_dataloader": {"global_batch": 3},
        },
    }
    options = dict(
        cutoff=2.0,
        keyspec=keys,
        target_property=["energy", "forces"],
        embedding_property=[],
        neighborlist_backend="ase",
    )
    expected_graphs = [from_atoms(None, atoms, **options) for atoms in atoms_list]
    statistics_by_mode = []
    for mode in ("memory", "lmdb", "on_the_fly"):
        cfg["dataset"]["storage_mode"] = mode
        cfg["dataset"]["shard_dirs"] = [str(tmp_path / f"cache-{mode}")]
        module = build_datamodule(cfg, None, ["energy", "forces"], [])
        module.prepare_data()
        module.setup("fit")
        if mode == "lmdb":
            assert module.train_dataset.datasets[0].metadata["codec"] == ARRAY_CODEC
        element, references = prepare_atomic_energies(cfg, module)
        assert element.zs == [1, 8]
        assert references[0] == pytest.approx({1: -1.0, 8: -2.0}, abs=1e-12)
        statistics = compute_statistics(cfg, module, element, references)
        assert statistics[0]["num_graphs"] == 4
        assert statistics[0]["rms_forces"][1] == pytest.approx(
            math.sqrt(0.045), abs=1e-12
        )
        statistics_by_mode.append(statistics[0])
        graphs = [
            graph for batch in module.train_dataloader() for graph in batch.to_graphs()
        ]
        for actual, expected in zip(graphs, expected_graphs):
            for name, value in expected.items():
                if torch.is_tensor(value):
                    assert actual[name].dtype == value.dtype
                    torch.testing.assert_close(
                        actual[name].reshape(value.shape),
                        value,
                        rtol=0,
                        atol=0,
                        check_device=False,
                    )
        if hasattr(module.train_dataset, "close"):
            module.train_dataset.close()
    for key in ("rms_forces", "mean_energy", "avg_num_neighbors"):
        assert all(
            item[key] == statistics_by_mode[0][key] for item in statistics_by_mode
        )

    def no_source(*args, **kwargs):
        raise AssertionError("Warm training must not open sources or construct graphs")

    monkeypatch.setattr("tace.dataset.sources.read_all_files", no_source)
    monkeypatch.setattr("tace.dataset.build.from_records", no_source)
    cfg["dataset"]["shard_dirs"] = [str(tmp_path / "cache-lmdb")]
    cfg["dataset"]["storage_mode"] = "lmdb"
    warm = build_datamodule(cfg, None, ["energy", "forces"], [])
    warm.setup("fit")
    assert sum(batch.num_graphs for batch in warm.train_dataloader()) == 4
    warm.train_dataset.close()


@pytest.mark.parametrize("context", multiprocessing.get_all_start_methods())
def test_aselmdb_online_loader_process_reuse(tmp_path, context):
    from tace.dataset.build import OnTheFlyGraphDataset
    from tace.dataset.io.read import read_all_files

    pytest.importorskip("ase_db_backends.aselmdb")
    filename = tmp_path / "structures.aselmdb"
    write_reader_database(filename)
    keys = reader_keys()
    source = read_all_files(filename, ["energy", "forces"], keys, [], reader="aselmdb")
    options = dict(
        cutoff=2.0,
        keyspec=keys,
        target_property=["energy", "forces"],
        embedding_property=[],
        neighborlist_backend="ase",
    )
    dataset = OnTheFlyGraphDataset(source, options)
    expected = dataset[0].energy.clone()  # Open the environment before forking.
    loader = GraphDataLoader(
        dataset,
        batch_size=2,
        num_workers=1,
        multiprocessing_context=context,
        timeout=30,
    )
    actual = next(iter(loader))
    torch.testing.assert_close(actual.energy[:1], expected)
    assert actual.energy.dtype == torch.float64


@pytest.fixture
def structures():
    frames = []
    for index, symbols in enumerate(("H2", "O", "HO", "H2O")):
        atoms = Atoms(symbols)
        atoms.positions = np.arange(len(atoms) * 3).reshape(-1, 3) * 0.2
        atoms.calc = SinglePointCalculator(
            atoms, energy=-float(index + 1), forces=np.zeros((len(atoms), 3))
        )
        frames.append(atoms)
    return frames


@pytest.fixture
def sqlite_source(tmp_path, structures):
    path = tmp_path / "structures.db"
    with connect(path) as database:
        for atoms in structures:
            database.write(atoms)
    return path


def _track_connections(monkeypatch):
    connections = []
    real_connect = sqlite3.connect

    def track(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", track)
    return connections


def _assert_closed(connections):
    assert connections
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def _options():
    return dict(
        cutoff=2.0,
        keyspec=KeySpecification(),
        target_property=["energy", "forces"],
        embedding_property=[],
        neighborlist_backend="ase",
    )


def test_wrapped_sqlite_source_closes_and_reopens_readonly(sqlite_source, monkeypatch):
    original = sqlite_source.read_bytes()
    connections = _track_connections(monkeypatch)
    source = read_all_files(
        sqlite_source, ["energy", "forces"], _options()["keyspec"], reader="ase_db"
    )
    subset = IndexedSource(source, [3, 0, 3])
    assert [len(record) for record in subset.get_records([0, 1, 2])] == [3, 2, 3]
    subset.close()
    subset.close()
    _assert_closed(connections)

    assert len(subset.get_record(1)) == 2
    assert len(connections) == 2
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connections[-1].execute("DELETE FROM systems")
    subset.close()
    _assert_closed(connections)
    assert sqlite_source.read_bytes() == original
    sqlite_source.unlink()


@pytest.mark.parametrize("mode", ["memory", "lmdb"])
def test_offline_graphs_release_raw_source_and_split_readers(
    tmp_path, sqlite_source, monkeypatch, mode
):
    monkeypatch.chdir(tmp_path)
    connections = _track_connections(monkeypatch)
    loader = {
        "_target_": "tace.dataset.dataloader.GraphDataLoader",
        "global_batch": 2,
        "num_workers": 0,
    }
    cfg = {
        "misc": {"device": "cpu", "seed": 42},
        "model": {"config": {"cutoff": 2.0}},
        "dataset": {
            "reader": "ase_db",
            "sources": {"s": {"train": str(sqlite_source), "valid_ratio": 0.5}},
            "keys": _options()["keyspec"],
            "storage_mode": mode,
            "shard_dirs": [str(tmp_path / "graphs")],
            "neighborlist_backend": "ase",
            "train_dataloader": loader,
            "valid_dataloader": dict(loader),
        },
    }
    module = build_datamodule(cfg, None, ["energy", "forces"], [])
    module.setup("fit")
    assert len(connections) == 2  # Validation reopens the shared raw source.
    _assert_closed(connections)
    sqlite_source.unlink()
    for dataset in (module.train_dataset, module.val_dataset):
        assert len(dataset) == 2
        assert len(dataset.__getitems__([0, 1])) == 2
        dataset.close()

    if mode == "lmdb":

        def no_raw_source(*args, **kwargs):
            pytest.fail("Completed graph caches must not reopen raw sources")

        monkeypatch.setattr("tace.dataset.sources.read_all_files", no_raw_source)
        warm = build_datamodule(cfg, None, ["energy", "forces"], [])
        warm.setup("fit")
        assert len(warm.train_dataset) == len(warm.val_dataset) == 2
        warm.train_dataset.close()
        warm.val_dataset.close()
    _assert_closed(connections)


@pytest.mark.parametrize("mode", ["memory", "lmdb", "multi_gpu"])
def test_failed_offline_build_releases_source(
    tmp_path, sqlite_source, monkeypatch, mode
):
    connections = _track_connections(monkeypatch)
    source = read_all_files(
        sqlite_source, ["energy", "forces"], _options()["keyspec"], reader="ase_db"
    )

    def fail(*args, **kwargs):
        raise RuntimeError("injected graph failure")

    if mode == "multi_gpu":
        monkeypatch.setattr(
            "tace.dataset.build.graph_devices", lambda *args: ["cuda:0", "cuda:1"]
        )
        monkeypatch.setattr("tace.dataset.build.write_multi_gpu_graphs", fail)
    else:
        monkeypatch.setattr("tace.dataset.build.from_records", fail)
    with pytest.raises(RuntimeError, match="injected graph failure"):
        create_graphs(
            source,
            None,
            _options(),
            "train",
            [tmp_path / "graphs"],
            storage_mode="lmdb" if mode == "multi_gpu" else mode,
        )
    _assert_closed(connections)
    assert len(source.get_record(0)) == 2
    source.close()
    _assert_closed(connections)


def test_online_graphs_keep_source_available_and_reopen_after_close(
    tmp_path, sqlite_source, monkeypatch
):
    connections = _track_connections(monkeypatch)
    source = ASEDatabaseSource(sqlite_source)
    dataset = create_graphs(
        source, None, _options(), "train", [tmp_path], storage_mode="on_the_fly"
    )
    assert connections == []
    assert dataset[0].num_nodes == 2
    assert len(connections) == 1
    assert connections[0].execute("SELECT COUNT(*) FROM systems").fetchone() == (4,)
    dataset.close()
    _assert_closed(connections)
    assert dataset[3].num_nodes == 3
    assert len(connections) == 2
    dataset.close()
    _assert_closed(connections)


def test_cache_hit_releases_an_already_open_raw_source(
    tmp_path, sqlite_source, monkeypatch
):
    connections = _track_connections(monkeypatch)
    source = ASEDatabaseSource(sqlite_source)
    arguments = (source, None, _options(), "train", [tmp_path / "graphs"])
    cold = create_graphs(*arguments)
    cold.close()
    _assert_closed(connections)
    source.get_record(0)

    def no_records(*args, **kwargs):
        pytest.fail("A cache published after source discovery must not read raw rows")

    monkeypatch.setattr(source, "get_records", no_records)
    warm = create_graphs(*arguments)
    assert len(warm) == 4
    _assert_closed(connections)
    warm.close()


def test_trajectory_source_releases_real_file_and_reopens(tmp_path, structures):
    path = tmp_path / "structures.traj"
    write(path, structures)
    source = ASEFileSource(path)
    assert len(source.get_record(0)) == 2
    reader = source._trajectory
    source.close()
    assert reader.backend._fd.closed
    assert len(source.get_record(3)) == 3
    source.close()
    path.unlink()


def test_record_cache_wrappers_release_store_and_reopen(tmp_path, structures):
    dataset = write_records(
        (record_from_atoms(atoms) for atoms in structures), [tmp_path / "records"]
    )
    assert dataset.metadata["codec"] == ARRAY_CODEC
    source = IndexedSource(
        ConcatSource(
            [
                BoundSource(
                    RecordSource(dataset, "records"), _options()["keyspec"], [], []
                )
            ]
        ),
        [3, 0],
    )
    assert len(source.get_record(0)) == 3
    assert dataset._opened
    source.close()
    assert not dataset._opened
    assert len(source.get_record(1)) == 2
    assert dataset._opened
    source.close()


def test_aselmdb_shared_readers_can_release_and_reopen(
    tmp_path, structures, monkeypatch
):
    pytest.importorskip("ase_db_backends.aselmdb")
    path = tmp_path / "structures.aselmdb"
    real_open = lmdb.open

    def small_open(*args, **kwargs):
        kwargs["map_size"] = 1 << 20
        return real_open(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(lmdb, "open", small_open)
        with connect(path) as database:
            for atoms in structures:
                database.write(atoms)
    first = ASEDatabaseSource(path, lmdb=True)
    second = ASEDatabaseSource(path, lmdb=True)
    assert len(first.get_record(0)) == len(second.get_record(0)) == 2
    shared = first._lmdb()
    assert shared is second._lmdb()
    first.close()
    with pytest.raises(lmdb.Error):
        shared.stat()
    assert len(second.get_record(3)) == 3
    assert len(first.get_record(1)) == 1
    first.close()
    second.close()
    path.unlink()
