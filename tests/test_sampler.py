"""Coverage, distribution, bounded memory and checkpoint semantics of sampling."""

import itertools
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint

from tace.dataset.augmentation import AugmentedDataset
from tace.dataset.dataloader import build_graph_dataloader
from tace.dataset.graph import GraphData
from tace.dataset.sampler import EpochSampler
from tace.dataset.sources import SourceDataset
from tace.lightning.callbacks import EpochSamplerCallback
from tace.lightning.datamodule import GraphDataModule


def make_graphs(sizes):
    return [
        GraphData(
            num_nodes=n,
            edge_index=torch.zeros((2, e), dtype=torch.long),
            entropy=torch.ones(1),
            energy_weight=torch.ones(1),
            x=torch.tensor([i]),
        )
        for i, (n, e) in enumerate(sizes)
    ]


@pytest.mark.parametrize("ranks, batch", [(1, 5), (3, 8), (4, 2), (6, 512)])
def test_global_batches_and_resume(ranks, batch):
    graphs = make_graphs([(i % 9 + 1, i % 27) for i in range(63)])
    data = SourceDataset([graphs[:60], graphs[60:]], [120, 15])

    def sampler(rank):
        return EpochSampler(
            data, rank=rank, num_replicas=ranks, seed=42, global_batch=batch
        )

    previous = None
    for epoch in range(2):
        streams = []
        for rank in range(ranks):
            stream = sampler(rank)
            stream.set_epoch(epoch)
            streams.append(list(stream))
            stream.advance()
            restored = sampler(rank)
            restored.load_state_dict(stream.state_dict())
            assert list(restored) == streams[-1][1:]
        seen = []
        for step, parts in enumerate(zip(*streams, strict=True)):
            assert all(parts)
            indices = list(itertools.chain.from_iterable(parts))
            real = [i for i in indices if i < len(data)]
            assert len(real) == min(batch, 135 - step * batch)
            draw = np.arange(step * batch, step * batch + len(real), dtype=np.uint64)
            assert sorted(real) == sorted(stream.indices(draw, epoch))
            assert sum(int(g.entropy) for g in data[indices]) == len(real)
            seen.extend(real)
        assert np.bincount(seen).tolist() == [2] * 60 + [5] * 3
        if epoch:
            assert seen != previous
        previous = seen
    with pytest.raises(ValueError, match="global_batch"):
        EpochSampler(
            data, global_batch=batch + 1, rank=rank, num_replicas=ranks, seed=42
        ).load_state_dict(stream.state_dict())


def test_extra_samples_are_global_and_resumable():
    data = SourceDataset([make_graphs([(3, 6)] * n) for n in (5, 2, 6)], [5, 16, 0])
    data.extra_global_batch = {2: 2}
    streams = []
    for rank in range(3):
        sampler = EpochSampler(data, global_batch=8, rank=rank, num_replicas=3, seed=19)
        streams.append(list(sampler))
        sampler.advance()
        sampler.load_state_dict(sampler.state_dict())
        assert list(sampler) == streams[-1][1:]
    batches = []
    for parts in zip(*streams, strict=True):
        # Two extra structures across three ranks: one rank gets a masked copy.
        assert all(part[-1] >= 7 and max(part[:-1]) < 7 for part in parts)
        assert sum(i >= len(data) for part in parts for i in part) == 1
        batches.append([i for part in parts for i in part if i < len(data)])
    assert [len(b) for b in batches] == [10, 10, 7]
    assert all(len({i for i in b if i >= 7}) == 2 for b in batches)
    assert np.bincount(sum(batches, [])).tolist() == [1] * 5 + [8] * 2 + [1] * 6


def test_variable_rank_load():
    data = SourceDataset([make_graphs([(100, 1500)] * 2 + [(10, 150)] * 20)])
    samplers = [
        EpochSampler(data, global_batch=22, num_replicas=4, rank=i) for i in range(4)
    ]
    rows = [next(iter(s)) for s in samplers]
    assert sorted(map(len, rows)) == [1, 1, 10, 10]
    for row in rows:
        assert data.get_sizes(row).sum(0).tolist() == [100, 1500]


@pytest.mark.parametrize("ranks", [1, 3, 6])
def test_atom_budget_follows_shuffled_stream(ranks):
    counts = [1, 8, 3, 2, 7, 2, 1, 6, 4, 1]
    data = SourceDataset([make_graphs([(n, 2 * n) for n in counts])], [27])
    args = dict(global_max_atoms=10, num_replicas=ranks, seed=42)
    streams = [EpochSampler(data, rank=i, **args) for i in range(ranks)]
    for epoch in (0, 1, 2):
        for sampler in streams:
            sampler.set_epoch(epoch)
        draw = sampler.indices(np.arange(27, dtype=np.uint64), epoch)
        expected = []
        for i in draw:
            if not expected or sum(counts[j] for j in expected[-1]) + counts[i] > 10:
                expected.append([])
            expected[-1].append(i)
        assert len(sampler) == len(expected)
        for parts, batch in zip(zip(*streams, strict=True), expected, strict=True):
            real = [i for part in parts for i in part if i < len(data)]
            assert all(parts) and sorted(real) == sorted(batch)
            if ranks == 1:
                assert real == batch
        sampler.advance()
        restored = EpochSampler(data, rank=sampler.rank, **args)
        restored.load_state_dict(sampler.state_dict())
        assert list(restored) == list(sampler)


def test_atom_budget_tail_and_chunk_boundary():
    data = SourceDataset([make_graphs([(3, 0)])], [65539])
    sampler = EpochSampler(data, global_max_atoms=10, shuffle=False)
    assert len(sampler) == 21847
    assert sampler.offsets[-3:].tolist() == [65535, 65538, 65539]
    exact = EpochSampler(data, global_max_atoms=12, shuffle=False)
    assert len(exact) == 16385
    assert exact.offsets[-2:].tolist() == [65536, 65539]
    for last, expected in [(4, [[0], [1, 2]]), (3, [[0]])]:
        data = SourceDataset([make_graphs([(7, 0), (6, 0), (last, 0)])])
        assert (
            list(EpochSampler(data, global_max_atoms=10, shuffle=False, drop_last=True))
            == expected
        )
    with pytest.raises(ValueError, match="7 atoms"):
        len(EpochSampler(data, global_max_atoms=6))


def test_global_batch_configuration():
    data = SourceDataset([make_graphs([(2, 2)] * 7)])
    opts = {"_target_": "tace.dataset.dataloader.GraphDataLoader", "global_batch": 4}
    for change, match in [
        ({"in_order": False}, "in_order"),
        ({"sampler": 1}, "another sampler"),
        ({"global_batch": 0}, "global_batch"),
        ({"global_max_atoms": 8}, "exactly one"),
        ({"global_batch": None}, "exactly one"),
        ({"global_batch": None, "global_max_atoms": 0}, "global_max_atoms"),
    ]:
        with pytest.raises(ValueError, match=match):
            build_graph_dataloader(opts | change, data, training=True)
    loader = build_graph_dataloader(opts, data, training=True)
    assert [b.num_graphs for b in loader] == [4, 3]
    assert loader.sampler.consumed == 0
    loader.mark_batch_complete()
    assert [b.num_graphs for b in loader] == [3]
    opts.update(global_batch=None, global_max_atoms=7)
    for training in (True, False):
        loader = build_graph_dataloader(opts, data, training=training)
        assert [b.num_graphs for b in loader] == [3, 3, 1]


@pytest.mark.parametrize("training", [False, True])
def test_drop_last_is_global(training):
    data = SourceDataset([make_graphs([(2, 2)] * 11)])
    opts = {
        "_target_": "tace.dataset.dataloader.GraphDataLoader",
        "global_batch": 5,
        "drop_last": True,
    }
    loader = build_graph_dataloader(opts, data, training=training)
    assert [b.num_graphs for b in loader] == [5, 5]
    opts["drop_last"] = False
    assert [
        b.num_graphs for b in build_graph_dataloader(opts, data, training=training)
    ] == [5, 5, 1]
    streams = [
        EpochSampler(data, global_batch=5, num_replicas=3, rank=i, drop_last=True)
        for i in range(3)
    ]
    for epoch in (0, 1):
        for s in streams:
            s.set_epoch(epoch)
        merged = [
            list(itertools.chain.from_iterable(row))
            for row in zip(*streams, strict=True)
        ]
        assert list(map(len, merged)) == [5, 5]
        assert len(set(merged[0] + merged[1])) == 10
    with pytest.raises(ValueError, match="drop_last"):
        EpochSampler(data, global_batch=5, num_replicas=3, rank=0).load_state_dict(
            streams[0].state_dict()
        )


def test_bounded_permutation_and_epoch_seed():
    data = range(400_000_000)
    stream = EpochSampler(data, global_batch=512, seed=3)
    tracemalloc.start()
    initial = next(iter(stream))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(set(initial)) == 512 and peak < 10_000_000
    stream.set_epoch(1)
    assert initial != next(iter(stream))


@pytest.mark.parametrize("limit", [{"global_batch": 6}, {"global_max_atoms": 6}])
def test_augmentation_resume(limit):
    graphs = make_graphs([(1, 0)] * 18)
    for g in graphs:
        g.initial_noncollinear_magmoms = torch.ones(1, 3)
    data = AugmentedDataset(
        SourceDataset([graphs]), {"rotate_vectors": ["initial_noncollinear_magmoms"]}
    )
    a = EpochSampler(data, **limit)
    it = iter(a)
    next(it)
    a.advance()
    b = EpochSampler(data, **limit)
    b.load_state_dict(a.state_dict())
    first, second = data[next(it)], data[next(iter(b))]
    for x, y in zip(first, second):
        assert torch.equal(
            x.initial_noncollinear_magmoms, y.initial_noncollinear_magmoms
        )
    assert not torch.equal(
        first[0].initial_noncollinear_magmoms, graphs[0].initial_noncollinear_magmoms
    )


def test_rotation_preserves_periodic_geometry_and_rotates_tensor_blocks():
    graph = GraphData(
        positions=torch.eye(3, dtype=torch.float64),
        lattice=torch.diag(torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64))[None],
        edge_shifts=torch.tensor([[1, -1, 0]]),
        forces=torch.arange(9, dtype=torch.float64).reshape(3, 3),
        stress=torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))[None],
        hessian=torch.arange(81, dtype=torch.float64).reshape(9, 3, 3),
        energy=torch.tensor([-1.0]),
    )
    ds = AugmentedDataset(
        [graph],
        {
            "rotate_vectors": ["positions", "forces"],
            "rotate_matrices": ["stress", "hessian"],
        },
    )
    out = ds.transform(graph, seed=23)
    rotation = out.positions.T
    torch.testing.assert_close(torch.linalg.det(rotation), rotation.new_tensor(1.0))
    torch.testing.assert_close(out.forces, graph.forces @ rotation.T)
    for name in ("stress", "hessian"):
        torch.testing.assert_close(out[name], rotation @ graph[name] @ rotation.T)

    def edge(data):
        shift = data.edge_shifts.double() @ data.lattice[0]
        return data.positions[1] - data.positions[0] + shift

    torch.testing.assert_close(edge(out), edge(graph) @ rotation.T)
    assert torch.equal(out.edge_shifts, graph.edge_shifts)
    assert torch.equal(out.energy, graph.energy)
    assert torch.equal(graph.positions, torch.eye(3, dtype=torch.float64))

    unlabeled = GraphData(
        graph,
        hessian=torch.zeros(1, dtype=torch.float64).expand(9, 3, 3),
        hessian_weight=torch.zeros(1),
    )
    replay = ds.transform(unlabeled, seed=23)
    assert replay.hessian is unlabeled.hessian
    torch.testing.assert_close(replay.forces, out.forces)


class SamplingModel(pl.LightningModule):
    """Small deterministic training loop for loader checkpoint tests."""

    def __init__(self, output_dir=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.2))
        self.output_dir = output_dir
        self.seen = []

    def configure_callbacks(self):
        from tace.lightning.model import LightningWrapperModel

        return LightningWrapperModel.configure_callbacks(self)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.002)

    def training_step(self, batch, batch_idx):
        self.seen.extend(batch.x.flatten().long().tolist())
        return (self.weight * batch.x / 23 - 0.1).square().mean()

    def validation_step(self, batch, batch_idx):
        return (self.weight * batch.x / 23 - 0.1).square().mean()

    def on_train_end(self):
        if self.output_dir is not None:
            torch.save(
                {"seen": self.seen, "weight": self.weight.detach().cpu()},
                Path(self.output_dir) / f"rank-{self.global_rank}.pt",
            )


def sampling_data(
    workers=0, samples=10, batch_size=3, validation=False, by_atoms=False
):
    loader = {
        "_target_": "tace.dataset.dataloader.GraphDataLoader",
        "global_batch": batch_size,
        "shuffle": True,
        "num_workers": workers,
    }
    if workers:
        loader.update(prefetch_factor=3, persistent_workers=True)
    if by_atoms:
        loader.update(global_batch=None, global_max_atoms=14)
    data = GraphDataModule(
        {
            "dataset": {
                "train_dataloader": loader,
                "valid_dataloader": dict(loader, shuffle=False),
                "sources": {
                    "a": {"train": "a.xyz", "valid": "b.xyz" if validation else None}
                },
            },
            "model": {"config": {}},
            "misc": {"global_seed": 11},
        },
        None,
        [],
        [],
    )
    graphs = [
        GraphData(num_nodes=1, x=torch.tensor([[i]], dtype=torch.float32))
        for i in range(23 if samples is None else samples)
    ]
    data.train_dataset = SourceDataset([graphs])
    if by_atoms:
        data.train_dataset = SourceDataset(
            [make_graphs([(i, 0) for i in range(1, 11)])]
        )
    data._elements_ready = True
    if validation:
        data.val_dataset = SourceDataset([graphs[:4]])
    return data


def test_default_loader_and_checkpoint_origin():
    ordinary = sampling_data(samples=None)
    assert len(ordinary.train_dataloader()) == 8
    assert isinstance(ordinary.train_dataloader().sampler, EpochSampler)

    data = sampling_data()
    data.train_dataloader().mark_batch_complete()
    data.train_dataloader()  # In-memory rebuilding is not checkpoint recovery.
    trainer = SimpleNamespace(state=SimpleNamespace(fn="fit"), datamodule=data)
    callback = EpochSamplerCallback()
    for checkpoint in ({}, {type(data).__qualname__: {}}):
        with pytest.raises(ValueError, match="no epoch sampler progress"):
            callback.on_load_checkpoint(trainer, None, checkpoint)
    checkpoint = {type(data).__qualname__: data.state_dict()}
    callback.on_load_checkpoint(trainer, None, checkpoint)
    trainer.state.fn = "test"
    callback.on_load_checkpoint(trainer, None, {})
    ordinary.trainer = trainer
    progress = ordinary.state_dict()
    ordinary.load_state_dict(data.state_dict())
    assert ordinary.state_dict() == progress


def sampling_trainer(directory, **kwargs):
    options = dict(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=directory,
        callbacks=[
            ModelCheckpoint(
                dirpath=directory,
                filename="{step}",
                every_n_train_steps=1,
                save_top_k=-1,
                save_last=True,
                save_on_train_epoch_end=False,
            )
        ],
    )
    options.update(kwargs)
    return pl.Trainer(**options)


@pytest.mark.parametrize("workers, accumulation", [(0, 1), (2, 1), (2, 2)])
def test_lightning_resume_with_prefetch(tmp_path, workers, accumulation):
    reference = SamplingModel()
    trainer = sampling_trainer(tmp_path / "full", accumulate_grad_batches=accumulation)
    trainer.fit(reference, datamodule=sampling_data(workers))
    expected = list(reference.seen)
    for step in (1, 4 // accumulation):
        checkpoint = tmp_path / "full" / f"step={step}.ckpt"
        state = torch.load(checkpoint, weights_only=False)
        loader_state = state["loops"]["fit_loop"]["state_dict"]["combined_loader"][0]
        completed = min(step * accumulation * 3, 10)
        assert loader_state["sampler"]["consumed"] == step * accumulation
        resumed = SamplingModel()
        sampling_trainer(
            tmp_path / f"resumed-{step}", accumulate_grad_batches=accumulation
        ).fit(
            resumed,
            datamodule=sampling_data(workers),
            ckpt_path=checkpoint,
        )
        assert resumed.seen == expected[completed:]
        torch.testing.assert_close(resumed.weight, reference.weight, rtol=0, atol=0)


def test_atom_budget_variable_epoch_length_and_resume(tmp_path):
    stream = sampling_data(by_atoms=True).train_dataloader().sampler
    batches, lengths = [], []
    for epoch in range(3):
        stream.set_epoch(epoch)
        lengths.append(len(stream))
        batches.extend(stream)
    assert len(set(lengths)) > 1
    model = SamplingModel()
    trainer = sampling_trainer(tmp_path / "full")
    trainer.fit(model, datamodule=sampling_data(by_atoms=True))
    assert trainer.global_step == sum(lengths)
    assert model.seen == list(itertools.chain.from_iterable(batches))
    for step in (lengths[0], lengths[0] + 1):
        resumed = SamplingModel()
        sampling_trainer(tmp_path / str(step)).fit(
            resumed,
            datamodule=sampling_data(by_atoms=True),
            ckpt_path=tmp_path / "full" / f"step={step}.ckpt",
        )
        assert resumed.seen == list(itertools.chain.from_iterable(batches[step:]))
        torch.testing.assert_close(resumed.weight, model.weight, rtol=0, atol=0)


@pytest.mark.parametrize("max_steps, reload", [(4, 0), (-1, 0), (4, 1)])
def test_resume_after_max_steps(tmp_path, max_steps, reload):
    stopped = SamplingModel()
    trainer = sampling_trainer(tmp_path / "stopped", max_steps=2)
    trainer.fit(stopped, datamodule=sampling_data())
    checkpoint = tmp_path / "stopped" / "after-fit.ckpt"
    trainer.save_checkpoint(checkpoint)
    resumed = SamplingModel()
    sampling_trainer(
        tmp_path / "resumed",
        max_steps=max_steps,
        reload_dataloaders_every_n_epochs=reload,
    ).fit(resumed, datamodule=sampling_data(), ckpt_path=checkpoint)
    actual = stopped.seen + resumed.seen
    sampler = sampling_data().train_dataloader().sampler
    order = []
    for epoch in range(3):
        sampler.set_epoch(epoch)
        order.extend(itertools.chain.from_iterable(sampler))
    assert actual == (order if max_steps == -1 else order[:10])


@pytest.mark.parametrize("manual", [False, True])
def test_complete_training_resume(tmp_path, manual):
    import random

    from tace.lightning.callbacks import EMACallback
    from tace.training.metrics import SourceMetrics

    class Model(SamplingModel):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Linear(1, 1, bias=False)
            self.automatic_optimization = not manual
            self.train_metrics = SourceMetrics("train", ["a"], ["energy"])
            self.validated = []
            self.totals = []

        def configure_optimizers(self):
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.95)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
            }

        def training_step(self, batch, batch_idx):
            self.seen.extend(batch.x.flatten().long().tolist())
            y = self.model(batch.x).flatten()
            noise = torch.rand_like(y) + np.random.random() + random.random()
            loss = (y - noise).square().mean()
            self.train_metrics.moments[0, 0, 0] += loss.detach()
            if manual:
                optimizer = self.optimizers()
                optimizer.zero_grad()
                self.manual_backward(loss)
                optimizer.step()
                self.lr_schedulers().step()
            return loss

        def on_train_epoch_end(self):
            self.totals.append(self.train_metrics.moments.clone())
            self.train_metrics.reset()

        def on_validation_epoch_end(self):
            self.validated.append(self.global_step)
            self.log("val/test", float(self.global_step))

    def run(root, resume=None):
        ema = EMACallback()
        callbacks = [
            ema,
            ModelCheckpoint(
                dirpath=root / "step",
                filename="{step}",
                save_top_k=-1,
                every_n_train_steps=2,
                save_on_train_epoch_end=False,
            ),
            ModelCheckpoint(
                dirpath=root / "epoch",
                filename="{epoch}",
                save_top_k=-1,
                save_on_train_epoch_end=True,
            ),
        ]
        trainer = sampling_trainer(
            root,
            callbacks=callbacks,
            check_val_every_n_epoch=None,
            val_check_interval=4,
            num_sanity_val_steps=0,
        )
        model = Model()
        trainer.fit(
            model,
            datamodule=sampling_data(validation=True, batch_size=4, samples=None),
            ckpt_path=resume,
        )
        return (
            model,
            ema.ema.state_dict(),
            trainer.optimizers[0].state_dict(),
            model.lr_schedulers().state_dict(),
        )

    root = tmp_path / "full"
    full, *state = run(root)
    assert full.validated == [4, 6, 8, 12, 12, 16, 18]
    for path, offset, step in [
        ("step/step=2.ckpt", 8, 2),
        ("step/step=4.ckpt", 16, 4),
        ("step/step=12.ckpt", 46, 12),
        ("epoch/epoch=0.ckpt", 23, 6),
    ]:
        resumed, *restored = run(tmp_path / str(step), root / path)
        assert resumed.seen == full.seen[offset:]
        assert resumed.validated == [s for s in full.validated if s > step]
        torch.testing.assert_close(
            resumed.model.weight, full.model.weight, rtol=0, atol=0
        )
        torch.testing.assert_close(restored, state, rtol=0, atol=0)
        torch.testing.assert_close(
            resumed.totals, full.totals[step // 6 :], rtol=0, atol=0
        )


@pytest.mark.parametrize("by_atoms", [False, True])
def test_validation_checkpoint_and_loader_reload(tmp_path, by_atoms):
    checkpoint = ModelCheckpoint(
        dirpath=tmp_path / "full",
        filename="{epoch}",
        save_top_k=-1,
        every_n_epochs=1,
        save_on_train_epoch_end=False,
    )
    full = SamplingModel()
    sampling_trainer(
        tmp_path / "full", callbacks=[checkpoint], reload_dataloaders_every_n_epochs=1
    ).fit(full, datamodule=sampling_data(validation=True, by_atoms=by_atoms))
    resumed = SamplingModel()
    sampling_trainer(tmp_path / "resumed", reload_dataloaders_every_n_epochs=1).fit(
        resumed,
        datamodule=sampling_data(validation=True, by_atoms=by_atoms),
        ckpt_path=tmp_path / "full" / "epoch=0.ckpt",
    )
    assert resumed.seen == full.seen[10:]
    torch.testing.assert_close(resumed.weight, full.weight, rtol=0, atol=0)


@pytest.mark.parametrize(
    "options", [{"overfit_batches": 1}, {"limit_train_batches": 2}]
)
def test_trainer_rejects_implicit_subsampling(tmp_path, options):
    with pytest.raises(ValueError, match="EpochSampler"):
        sampling_trainer(tmp_path, **options).fit(
            SamplingModel(), datamodule=sampling_data()
        )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA devices")
@pytest.mark.parametrize("by_atoms", [False, True])
def test_distributed_lightning_resume(tmp_path, by_atoms):
    def data():
        dm = sampling_data(workers=1, samples=9, batch_size=6)
        if by_atoms:
            dm.cfg["dataset"]["train_dataloader"].update(
                global_batch=None, global_max_atoms=6
            )
        return dm

    full_dir = tmp_path / "full"
    full_dir.mkdir()
    sampling_trainer(
        full_dir, accelerator="gpu", devices=2, strategy="ddp_spawn", max_epochs=3
    ).fit(
        SamplingModel(output_dir=full_dir),
        datamodule=data(),
    )
    resumed_dir = tmp_path / "resumed"
    resumed_dir.mkdir()
    sampling_trainer(
        resumed_dir, accelerator="gpu", devices=2, strategy="ddp_spawn", max_epochs=3
    ).fit(
        SamplingModel(output_dir=resumed_dir),
        datamodule=data(),
        ckpt_path=full_dir / "step=1.ckpt",
    )
    rank_streams = []
    for rank in range(2):
        full = torch.load(full_dir / f"rank-{rank}.pt", weights_only=True)
        resumed = torch.load(resumed_dir / f"rank-{rank}.pt", weights_only=True)
        assert resumed["seen"] == full["seen"][3:]
        torch.testing.assert_close(resumed["weight"], full["weight"], rtol=0, atol=0)
        rank_streams.append(full["seen"])
    assert sorted(itertools.chain.from_iterable(rank_streams)) == sorted(
        list(range(9)) * 3
    )
