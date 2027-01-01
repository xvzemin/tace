import pickle
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from tace.dataset.statistics import balanced_element_weights
from tace.training.loss import UncertaintyLoss, WeightedSumLoss
from tace.training.loss.labels import has_valid_labels, prepare_tensor_loss_counts
from tace.training.loss.reductions import tensor_loss
from tace.training.loss.registry import LOSS_FN, available_losses_by_property
from tace.training.metrics import SourceMetrics


@pytest.mark.parametrize("prefix", ["train", "val", "test"])
def test_shared_step_uses_input_labels(prefix):
    from tace.lightning.model import LightningWrapperModel

    energy = torch.tensor([-10.0, -8.0], dtype=torch.float64)
    batch = {"ptr": torch.tensor([0, 2, 3]), "energy": energy.clone()}
    parameter = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    seen = []

    def process(labels, stage):
        output = {"energy": parameter.expand_as(energy)}
        return output, (output["energy"] - labels["energy"]).square().mean()

    def metrics_update(output, labels):
        seen.append(labels["energy"])

    wrapper = SimpleNamespace(
        _process_batch=process,
        trainer=SimpleNamespace(loggers=[]),
        sync_dist=False,
        log=lambda *args, **kwargs: None,
        optimizers=lambda: SimpleNamespace(param_groups=[{"lr": 0.01}]),
        train_loss=SimpleNamespace(update=lambda *args: None),
        **{f"{prefix}_metrics": SimpleNamespace(update=metrics_update)},
    )
    loss = LightningWrapperModel._shared_step(wrapper, batch, prefix)
    gradient = torch.autograd.grad(loss, parameter)[0]
    torch.testing.assert_close(gradient, 2 * (parameter - energy).mean())
    torch.testing.assert_close(seen, [energy])
    torch.testing.assert_close(batch["energy"], energy)


def test_epoch_loss_weights_ignore_unused_cached_fields():
    from tace.lightning import model as lit_model

    weights = []
    wrapper = SimpleNamespace(
        _process_batch=lambda b, stage: ({}, b["energy"].mean()),
        sync_dist=False,
        log=lambda name, value, **kw: weights.append((value, kw["batch_size"])),
        val_metrics=SimpleNamespace(update=lambda *args: None),
    )
    first = {"ptr": torch.tensor([0, 3, 5]), "energy": torch.tensor([1.0, 3.0])}
    second = {"ptr": torch.tensor([0, 4]), "energy": torch.tensor([8.0])}
    for batch in (first, {**first, "stress": torch.ones(2, 3, 3)}, second):
        lit_model.LightningWrapperModel._shared_step(wrapper, batch, "val")
    assert [n for _, n in weights] == [2, 2, 1]
    last_loss, last_count = weights[-1]
    for first_loss, first_count in weights[:2]:
        epoch_loss = (first_loss * first_count + last_loss * last_count) / (
            first_count + last_count
        )
        assert epoch_loss == 4.0


@pytest.mark.parametrize("prefix", ["val", "test"])
def test_distributed_epoch_loss_uses_global_batch_size(monkeypatch, prefix):
    from tace.lightning.model import LightningWrapperModel

    logged = []
    counts = []

    def reduce(values, op):
        counts.append(values.tolist())
        values.add_(values.new_tensor([2, 3]))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    loss = WeightedSumLoss([{"type": "mse_energy"}])
    wrapper = SimpleNamespace(
        loss_fn=loss,
        sync_dist=True,
        _process_batch=lambda b, stage: ({}, loss({"energy": torch.ones(2)}, b)),
        log=lambda name, value, **kw: logged.append((name, kw["batch_size"])),
        **{f"{prefix}_metrics": SimpleNamespace(update=lambda *args: None)},
    )
    batch = dict(
        ptr=torch.arange(3),
        source_idx=torch.zeros(2, dtype=torch.long),
        energy=torch.zeros(2),
        energy_weight=torch.tensor([1.0, 0.0]),
        entropy=torch.tensor([1.0, 0.0]),
    )
    value = LightningWrapperModel._shared_step(wrapper, batch, prefix)
    assert counts == [[1, 1]]
    assert value.item() == pytest.approx(2 / 3)
    assert logged == [(f"{prefix}/loss", 4)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["mse", "mae", "huber", "l2mae"])
def test_loss_precision(kind, dtype):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prediction = torch.tensor(
        [[1.0e8, 2.0, 3.0]], dtype=dtype, device=device, requires_grad=True
    )
    label = {
        "forces": torch.ones_like(prediction),
        "forces_weight": torch.ones(1, dtype=dtype, device=device),
        "entropy": torch.ones(1, dtype=dtype, device=device),
        "batch": torch.zeros(1, dtype=torch.long, device=device),
    }
    original = dict(label)
    error = prediction.double() - label["forces"].double()
    reference = {
        "mse": error.square().mean(),
        "mae": error.abs().mean(),
        "huber": torch.nn.functional.huber_loss(
            error, torch.zeros_like(error), delta=0.01
        ),
        "l2mae": torch.linalg.vector_norm(error, dim=-1).mean(),
    }[kind]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        actual = LOSS_FN[f"{kind}_forces"]({"forces": prediction}, label)
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, reference, atol=0, rtol=1e-14)
    gradient = torch.autograd.grad(actual, prediction, create_graph=True)[0]
    expected = torch.autograd.grad(reference, prediction, create_graph=True)[0]
    assert gradient.dtype == dtype
    torch.testing.assert_close(gradient, expected)
    if kind == "mse":
        second = torch.autograd.grad(gradient.sum(), prediction)[0]
        torch.testing.assert_close(second, torch.full_like(prediction, 2 / 3))
    assert all(label[key] is value for key, value in original.items())


@pytest.mark.parametrize("loss_type", [WeightedSumLoss, UncertaintyLoss])
def test_loss_compiled_precision(loss_type):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss = loss_type([{"type": "mse_energy"}]).to(device)
    prediction = torch.tensor(
        [1.0e20], dtype=torch.float32, device=device, requires_grad=True
    )
    label = {
        "energy": -prediction.detach(),
        "energy_weight": torch.ones(1, dtype=torch.float32, device=device),
        "entropy": torch.ones(1, dtype=torch.float32, device=device),
    }
    reference = (prediction.double() - label["energy"].double()).square().mean()
    compiled = torch.compile(loss, backend="aot_eager", fullgraph=True)
    actual = compiled({"energy": prediction}, label)
    assert actual.dtype == torch.float64 and torch.isfinite(actual)
    torch.testing.assert_close(actual, reference)
    actual.backward()
    torch.testing.assert_close(prediction.grad, 4 * prediction.detach())
    if loss_type is UncertaintyLoss:
        assert loss.log_sigmas["energy"].dtype == torch.float64
        torch.testing.assert_close(
            loss.log_sigmas["energy"].grad, 1 - reference.detach()
        )


@pytest.mark.parametrize("loss_type", [WeightedSumLoss, UncertaintyLoss])
def test_repeated_properties(loss_type):
    from tace.dataset.quantity import get_target_property

    terms = [
        {"type": "mae_forces", "weight": 0.5},
        {"type": "mse_forces", "weight": 2.0},
    ]
    assert get_target_property({"loss": {"terms": terms}}) == ["forces"]
    objective = loss_type(terms)
    forces = torch.full((2, 3), 2.0, requires_grad=True)
    labels = dict(
        forces=torch.zeros_like(forces),
        forces_weight=torch.ones(1),
        entropy=torch.ones(1),
        batch=torch.zeros(2, dtype=torch.long),
    )
    loss = objective({"forces": forces}, labels)
    expected = 0.5 * forces.abs().mean() + 2 * forces.square().mean()
    if loss_type is UncertaintyLoss:
        assert len(objective.log_sigmas) == 2
        expected = expected + sum(objective.log_sigmas.values())
    torch.testing.assert_close(loss, expected.double())
    loss.backward()
    torch.testing.assert_close(forces.grad, torch.full_like(forces, 8.5 / 6))
    if loss_type is UncertaintyLoss:
        assert [s.grad.item() for s in objective.log_sigmas.values()] == pytest.approx(
            [0, -7]
        )


@pytest.mark.parametrize("reduction", ["structure", "component"])
@pytest.mark.parametrize("key", ["direct_hessian", "hessian"])
def test_hessian_blocks(key, reduction):
    sizes = (1, 2, 3, 2)
    x = torch.arange(18 * 9, dtype=torch.float64).reshape(-1, 3, 3).requires_grad_()
    target = torch.zeros_like(x)
    target[-4:] = torch.nan
    labels = {
        key: target,
        f"{key}_weight": torch.tensor([1, 1, 1, 0]),
        "entropy": torch.ones(4),
        "ptr": torch.tensor([0, 1, 3, 6, 8]),
    }
    objective = WeightedSumLoss(
        [
            {"type": f"mae_diagonal_{key}", "weight": 2.0, "reduction": reduction},
            {"type": f"mse_off_diagonal_{key}", "weight": 0.5, "reduction": reduction},
        ],
    )
    diag, off = [], []
    for n, group in zip(sizes[:3], x.split([n * n for n in sizes])):
        mask = torch.eye(n, dtype=torch.bool).flatten()
        diag.append(group[mask].abs())
        if n > 1:
            off.append(group[~mask].square())

    def reduce(parts):
        if reduction == "component":
            return torch.cat(parts).mean()
        return torch.stack([part.mean() for part in parts]).mean()

    expected = 2 * reduce(diag) + 0.5 * reduce(off)
    for batch in (labels, prepare_tensor_loss_counts(labels, [key, key])):
        loss = objective({key: x}, batch)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(
            torch.autograd.grad(loss, x)[0],
            torch.autograd.grad(expected, x, retain_graph=True)[0],
        )


@pytest.mark.parametrize("reduction", ["structure", "component"])
def test_hvp_hessian_losses(reduction):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    response = torch.linspace(-2, 4, 24, dtype=torch.float64, device=device)
    response = response.reshape(4, 3, 2).requires_grad_()
    target = torch.zeros_like(response)
    target[-1] = torch.nan
    label = dict(
        hvp=target,
        ptr=torch.tensor([0, 1, 3, 4], device=device),
        batch=torch.tensor([0, 1, 1, 2], device=device),
        entropy=torch.ones(3, device=device),
        hessian_weight=torch.tensor([2.0, 1.0, 0.0], device=device),
    )
    names = ["mae_hvp_hessian", "l2mae_hvp_hessian", "huber_hvp_hessian"]
    options = {"num_vectors": 2, "displacement": 0.001, "reduction": reduction}
    objective = WeightedSumLoss(
        [
            {"type": names[0], **options},
            {"type": names[1], "weight": 0.5, **options},
            {"type": names[2], "weight": 2.0, **options, "delta": 0.5},
        ],
    )
    assert (objective.hvp_num_vectors, objective.hvp_displacement) == (2, 0.001)

    def reference(x):
        absolute = x.abs()
        huber = torch.where(absolute < 0.5, 0.5 * x.square(), 0.5 * (absolute - 0.25))
        return absolute.mean() + 0.5 * x.norm(dim=1).mean() + 2 * huber.mean()

    first, second = reference(response[:1]), reference(response[1:3])
    expected = (
        (2 * first + second) / 2
        if reduction == "structure"
        else (2 * first + 2 * second) / 3
    )
    for batch in (label, prepare_tensor_loss_counts(label, ["hessian"])):
        value = objective({"hvp": response}, batch)
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(
            torch.autograd.grad(value, response)[0],
            torch.autograd.grad(expected, response, retain_graph=True)[0],
        )
    label["hessian_weight"].zero_()
    assert objective({"hvp": response}, label) == 0


def test_loss_names():
    from tace.dataset.quantity import PROPERTIES

    groups = available_losses_by_property(include_special=True)
    for key, names in groups.items():
        assert key in PROPERTIES
        for name in names:
            assert name.startswith(("mse_", "mae_", "l2mae_", "huber_"))
            assert name.endswith("_" + key)
            assert pickle.loads(pickle.dumps(LOSS_FN[name])) is LOSS_FN[name]
    assert "mae_per_atom_energy" in groups["energy"]
    assert "huber_off_diagonal_direct_hessian" in groups["direct_hessian"]

    # Each ordinary target variant must be available in all four families.
    for names in available_losses_by_property().values():
        variants = {name.split("_", 1)[1] for name in names}
        for variant in variants:
            for kind in ("mae", "mse", "l2mae", "huber"):
                assert f"{kind}_{variant}" in names


def test_flat_loss_terms():
    from omegaconf import OmegaConf

    from tace.dataset.quantity import get_target_property

    terms = [
        {"type": "huber_forces"},
        {"type": "huber_forces", "delta": 0.1, "weight": 0.5},
        {"type": "mse_off_diagonal_direct_hessian"},
        {
            "type": "huber_hvp_hessian",
            "num_vectors": 2,
            "displacement": 0.002,
            "delta": 0.2,
        },
    ]
    cfg = OmegaConf.create({"loss": {"terms": terms}})
    loss = WeightedSumLoss(cfg.loss.terms)
    assert (
        get_target_property(cfg)
        == loss.properties
        == ["forces", "direct_hessian", "hessian"]
    )
    assert [term.weight for term in loss.terms] == [1.0, 0.5, 1.0, 1.0]
    assert (loss.hvp_num_vectors, loss.hvp_displacement) == (2, 0.002)
    assert loss.terms[-1].options["delta"] == 0.2
    assert OmegaConf.to_container(cfg.loss.terms) == terms


@pytest.mark.parametrize(
    "term",
    [
        {},
        {"type": "mse_forces", "weight": float("nan")},
        {"type": "mse_forces", "delta": 0.1},
        {"type": "huber_forces", "delta": 0},
        {"type": "mse_hvp_hessian", "num_vectors": 1.5},
        {"type": "mse_hvp_hessian", "displacement": 0},
    ],
)
def test_invalid_loss_term(term):
    with pytest.raises(ValueError):
        WeightedSumLoss([term])


def test_hvp_hessian_settings():
    names = ["mae_hvp_hessian", "mse_hvp_hessian"]
    loss = WeightedSumLoss([{"type": names[0]}, {"type": names[1]}])
    assert (loss.hvp_num_vectors, loss.hvp_displacement) == (1, None)
    for other in ({"num_vectors": 2}, {"displacement": 0.001}):
        with pytest.raises(ValueError, match="share num_vectors and displacement"):
            WeightedSumLoss([{"type": names[0]}, {"type": names[1], **other}])
    with pytest.raises(ValueError, match="full Hessian"):
        WeightedSumLoss([{"type": names[0]}, {"type": "mse_hessian"}])


@pytest.mark.parametrize("reduction", ["structure", "component"])
def test_streamed_hessian_metrics_and_loss(reduction):
    from tace.training.loss.hessian import HessianReduction

    sizes = [1, 7]
    labels = dict(
        ptr=torch.tensor([0, 1, 8]),
        entropy=torch.tensor([1.0, 0.5]),
        hessian_weight=torch.tensor([1.0, 1.7]),
        hessian=torch.randn(50, 3, 3, dtype=torch.float64),
        source_idx=torch.tensor([0, 1]),
    )
    pred = {"hessian": torch.randn_like(labels["hessian"])}
    dense = SourceMetrics("val", ["a", "b"], ["hessian"])
    dense.update(pred, labels)
    for kind in ("mse", "mae", "l2mae", "huber"):
        for suffix in ("hvp_", "diagonal_", "off_diagonal_"):
            options = {"reduction": reduction}
            if kind == "huber":
                options["delta"] = 0.7
            spec = (
                dict(options, num_vectors=2, displacement=0.003)
                if suffix == "hvp_"
                else options
            )
            name = kind + "_" + suffix + "hessian"
            objective = WeightedSumLoss([{"type": name, **spec}])
            reducer = HessianReduction(labels, objective, False)
            offset = 0
            for i, n in enumerate(sizes):
                blocks = pred["hessian"][offset : offset + n * n].reshape(n, n, 3, 3)
                for start in range(0, n, 4):
                    reducer(i, offset, start, blocks[start : start + 4])
                offset += n * n
            expected = LOSS_FN[name.replace("_hvp_", "_")](pred, labels, **options)
            torch.testing.assert_close(reducer.loss(0, labels), expected)
            torch.testing.assert_close(reducer.moments, dense.moments)


def test_empty_off_diagonal_loss():
    x = torch.ones(1, 3, 3, requires_grad=True)
    labels = dict(
        ptr=torch.tensor([0, 1]),
        entropy=torch.ones(1),
        source_idx=torch.zeros(1, dtype=torch.long),
        direct_hessian=torch.zeros_like(x),
        direct_hessian_weight=torch.ones(1),
    )
    objective = UncertaintyLoss(
        [{"type": "huber_off_diagonal_direct_hessian", "weight": 2.0}]
    )
    loss = objective({"direct_hessian": x}, labels)
    loss.backward()
    assert (
        loss == 0
        and not x.grad.any()
        and objective.log_sigmas["direct_hessian"].grad == 0
    )


def test_loss_coordinate_derivatives():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    positions = torch.ones(1, 3, dtype=torch.float32, device=device, requires_grad=True)
    weight = torch.tensor(2.0, dtype=torch.float32, device=device, requires_grad=True)
    forces = weight * positions.square().roll(1, dims=-1)
    loss = LOSS_FN["mse_curl_direct_forces"](
        {"direct_forces": forces}, {"positions": positions}
    )
    assert loss.dtype == torch.float64
    loss.backward()
    assert positions.grad is not None and torch.isfinite(positions.grad).all()
    assert weight.grad is not None and torch.isfinite(weight.grad)


@pytest.mark.parametrize("loss", ["mse", "mae", "huber", "l2mae"])
@pytest.mark.parametrize("voigt", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "key", ["stress", "virials", "direct_stress", "direct_virials"]
)
def test_tensor_loss_missing_labels(loss, voigt, key, prepared):
    reference = torch.arange(1.0, 10.0).reshape(1, 3, 3)
    target = torch.zeros_like(reference)
    missing = torch.full_like(target, float("nan"))
    pred = torch.cat([reference, missing]).requires_grad_()
    labels = {
        key: torch.cat([target, missing]),
        f"{key}_weight": torch.tensor([1.0, 0.0]),
        "entropy": torch.ones(2),
    }
    actual = tensor_loss(
        {key: pred},
        prepare_tensor_loss_counts(labels, [key]) if prepared else labels,
        key,
        loss,
        voigt=voigt,
    )
    reference = reference.requires_grad_()
    values = reference.flatten(1)
    if voigt:
        values = values[:, [0, 4, 8, 5, 2, 1]]
    if loss == "mse":
        expected = values.square().mean()
    elif loss == "mae":
        expected = values.abs().mean()
    elif loss == "huber":
        expected = torch.nn.functional.huber_loss(
            values, torch.zeros_like(values), delta=0.01
        )
    else:
        expected = torch.linalg.vector_norm(values)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    torch.testing.assert_close(
        pred.grad[:1], torch.autograd.grad(expected, reference)[0]
    )
    assert torch.isfinite(pred.grad).all() and not pred.grad[1].any()
    labels[f"{key}_weight"].zero_()
    pred.grad = None
    empty = tensor_loss(
        {key: pred},
        prepare_tensor_loss_counts(labels, [key]) if prepared else labels,
        key,
        loss,
        voigt=voigt,
    )
    empty.backward()
    assert empty == 0 and not pred.grad.any()
    if key == "stress":
        no_structures = {k: v[:0] for k, v in labels.items()}
        no_pred = pred.detach()[:0].requires_grad_()
        no_loss = tensor_loss(
            {key: no_pred},
            prepare_tensor_loss_counts(no_structures, [key])
            if prepared
            else no_structures,
            key,
            loss,
            voigt=voigt,
        )
        assert no_loss == 0 and not torch.autograd.grad(no_loss, no_pred)[0].numel()


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "kind,voigt,components", [("mse", False, 9), ("mae", True, 6), ("l2mae", True, 1)]
)
def test_tensor_loss_distributed_count(monkeypatch, prepared, kind, voigt, components):

    pred = {"stress": torch.ones(2, 3, 3, requires_grad=True)}
    label = {
        "stress": torch.zeros(2, 3, 3),
        "entropy": torch.ones(2),
        "stress_weight": torch.tensor([2.0, 0.0]),
    }
    single = torch.tensor(2.0 * (6**0.5 if kind == "l2mae" else 1))
    torch.testing.assert_close(
        tensor_loss(pred, label, "stress", kind, voigt=voigt), single
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    def reduce(count, op):
        units = 1 if prepared else components
        assert count.item() == units
        count.add_(2 * units)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    if prepared:
        label = prepare_tensor_loss_counts(label, ["stress"])
    torch.testing.assert_close(
        tensor_loss(pred, label, "stress", kind, voigt=voigt), single * (2 / 3)
    )


@pytest.mark.parametrize(
    "key", ["energy", "forces", "stress", "edge_forces", "hessian"]
)
def test_masked_metric_counts(key):
    shapes = {
        "energy": (3,),
        "forces": (5, 3),
        "stress": (3, 3, 3),
        "edge_forces": (4, 3),
        "hessian": (13, 3, 3),
    }
    labels = {
        f"{key}_weight": torch.tensor([2.0, 0.0, 0.0]),
        "batch": torch.tensor([0, 0, 1, 1, 1]),
        "ptr": torch.tensor([0, 2, 5, 5]),
        "edge_index": torch.tensor([[2, 0, 3, 1], [3, 1, 4, 0]]),
    }
    valid = {
        "energy": torch.tensor([True, False, False]),
        "forces": torch.tensor([True, True, False, False, False]),
        "stress": torch.tensor([True, False, False]),
        "edge_forces": torch.tensor([False, True, False, True]),
        "hessian": torch.tensor([True] * 4 + [False] * 9),
    }[key]
    target = torch.zeros(shapes[key], dtype=torch.float64)
    prediction = torch.arange(target.numel(), dtype=torch.float64).reshape_as(target)
    # Missing labels may be non-finite and must not enter the sums.
    prediction[~valid] = float("inf")
    target[~valid] = float("nan")
    reference = prediction[valid] - target[valid]
    metric = SourceMetrics("test", [], [key])
    labels[key] = target
    metric.update({key: prediction}, {**labels, f"{key}_weight": torch.zeros(3)})
    assert metric.compute() == {}
    metric.update({key: prediction}, labels)
    values = metric.compute()
    torch.testing.assert_close(values[f"test/{key}_mae"], reference.abs().mean() * 1000)
    torch.testing.assert_close(
        values[f"test/{key}_rmse"], reference.square().mean().sqrt() * 1000
    )
    assert metric.moments[0, 0, 2] == reference.numel()


@pytest.mark.parametrize("reduction", ["huber", "mae", "mse", "l2mae"])
def test_mixed_source_loss_does_not_dilute_labels(reduction):
    props = ["energy", "forces", "stress"]
    terms = [f"{reduction}_{p}" for p in props]
    loss = WeightedSumLoss([{"type": name} for name in terms])

    def evaluate(n):
        labels = {
            "source_idx": torch.arange(n),
            "entropy": torch.ones(n),
            "ptr": torch.arange(n + 1) * 2,
            "batch": torch.arange(n).repeat_interleave(2),
        }
        pred = {}
        scale = torch.tensor(1.0, requires_grad=True)
        for key, shape in zip(props, [(n,), (2 * n, 3), (n, 3, 3)]):
            labels[key + "_weight"] = (torch.arange(n) == 0).double()
            labels[key] = torch.zeros(shape)
            pred[key] = scale * torch.ones(shape)
        value = loss(pred, labels)
        return value, torch.autograd.grad(value, scale)[0]

    torch.testing.assert_close(evaluate(1), evaluate(3))


def test_padded_joint_loss_uses_global_label_counts(monkeypatch):
    from tace.execution.compile.joint import prepare_joint_labels
    from tace.execution.training.padding import padded_force_loss

    loss = padded_force_loss(
        WeightedSumLoss(
            [
                {"type": "mae_per_atom_energy"},
                {"type": "l2mae_forces"},
                {"type": "mae_voigt_stress"},
            ],
        )
    )
    labels = dict(
        ptr=torch.tensor([0, 2, 3]),
        batch=torch.tensor([0, 0, 1, 1, 1]),
        entropy=torch.ones(2),
        source_idx=torch.arange(2),
        energy=torch.zeros(2),
        forces=torch.zeros(5, 3),
        stress=torch.zeros(2, 3, 3),
        energy_weight=torch.ones(2),
        forces_weight=torch.ones(2),
        stress_weight=torch.tensor([1.0, 0.0]),
    )

    def reduce(counts, op):
        assert counts.tolist() == [2, 2, 3, 1]
        counts.add_(counts.new_tensor([1, 1, 4, 1]))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    data = prepare_joint_labels(loss, labels)
    forces = torch.tensor([[1.0, 0, 0]] * 5, requires_grad=True)
    value = loss(
        dict(
            energy=torch.tensor([2.0, 1.0]), forces=forces, stress=torch.ones(2, 3, 3)
        ),
        data,
    )
    assert value.item() == pytest.approx(2 * (2 / 3 + 3 / 7 + 1 / 2))
    value.backward()
    torch.testing.assert_close(forces.grad[:3, 0], forces.new_full((3,), 2 / 7))
    assert not forces.grad[3:].any()


@pytest.mark.parametrize("kind", ["mse", "mae", "l2mae", "huber"])
def test_free_forces_match_selected_atoms(kind):
    pred = torch.arange(15, dtype=torch.float64).reshape(5, 3).requires_grad_()
    labels = dict(
        forces=torch.full_like(pred, 120.0),
        fixed=torch.tensor([True, False, False, False, True]),
        batch=torch.tensor([0, 0, 0, 1, 1]),
        ptr=torch.tensor([0, 3, 5]),
        node_type=torch.tensor([0, 1, 0, 0, 1]),
        entropy=torch.ones(2),
        forces_weight=torch.tensor([2.0, 0.0]),
        source_idx=torch.arange(2),
    )
    kwargs = {"element_weights": [0.3, 1.5]}
    if "huber" in kind:
        kwargs["delta"] = 0.2
    loss = WeightedSumLoss([{"type": f"{kind}_free_forces", **kwargs}])
    expected = LOSS_FN[f"{kind}_forces"](
        {"forces": pred[1:3]},
        dict(
            forces=labels["forces"][1:3],
            node_type=labels["node_type"][1:3],
            batch=labels["batch"][1:3],
            entropy=labels["entropy"],
            forces_weight=labels["forces_weight"],
        ),
        **kwargs,
    )
    labels["forces"][[0, 3, 4]] = torch.nan
    actual = loss({"forces": pred}, labels)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0]
    )


@pytest.mark.parametrize("loss_type", [WeightedSumLoss, UncertaintyLoss])
def test_free_forces_empty_batch(loss_type):
    loss = loss_type([{"type": "l2mae_free_forces"}])
    pred = {"forces": torch.ones(2, 3, requires_grad=True)}
    label = dict(
        forces=torch.zeros(2, 3),
        batch=torch.zeros(2, dtype=torch.long),
        ptr=torch.tensor([0, 2]),
        entropy=torch.ones(1),
        forces_weight=torch.ones(1),
    )
    with pytest.raises(ValueError, match="fixed"):
        loss(pred, label)
    label["fixed"] = torch.ones(2, dtype=torch.bool)
    value = loss(pred, label)
    assert value == 0
    value.backward()
    assert not pred["forces"].grad.any()
    if loss_type is UncertaintyLoss:
        assert loss.log_sigmas["forces"].grad == 0


def test_fidelity_metrics_pool_components_before_reduction():
    metric = SourceMetrics(
        "train",
        ["aimd", "rattle", "other"],
        ["energy", "forces"],
        fidelities=["bulk", "bulk", "mol"],
    )
    label = {
        "source_idx": torch.tensor([0, 1, 1, 2, 1]),
        "ptr": torch.tensor([0, 1, 3, 4, 5, 6]),
        "batch": torch.tensor([0, 1, 1, 2, 3, 4]),
        "energy": torch.zeros(5),
        "forces": torch.zeros(6, 3),
        "energy_weight": torch.tensor([1, 1, 1, 1, 0]),
        "forces_weight": torch.tensor([1, 1, 1, 0, 0]),
        "fixed": torch.tensor([True, False, False, True, False, True]),
    }
    metric.update(
        {
            "energy": torch.tensor([1.0, 3.0, 5.0, 9.0, 99.0]),
            "forces": torch.tensor([1.0, 3.0, 3.0, 5.0, 9.0, 99.0])[:, None].expand(
                -1, 3
            ),
        },
        label,
    )
    values = metric.compute()
    assert values["train/aimd/energy_mae"] == 1000
    assert values["train/rattle/energy_mae"] == 4000
    assert values["train/fidelity/bulk/energy_mae"] == 3000
    assert values["train/fidelity/bulk/energy_rmse"] == pytest.approx(
        1000 * (35 / 3) ** 0.5
    )
    assert values["train/fidelity/bulk/forces_rmse"] == pytest.approx(
        1000 * (44 / 4) ** 0.5
    )
    assert "train/fidelity/mol/forces_mae" not in values
    assert values["train/free_forces_mae"] == 3000
    assert values["train/fidelity/bulk/fixed_forces_rmse"] == pytest.approx(
        1000 * 13**0.5
    )
    assert values["train/rattle/fixed_forces_mae"] == 5000
    assert "train/aimd/free_forces_mae" not in values
    assert "train/fidelity/mol/free_forces_mae" not in values
    assert "Head: bulk" in metric.format_table(values)
    assert values["train/energy_mae"] == 4500


def test_training_metric_epoch_reductions():
    properties = ["energy", "forces", "stress"]
    labels = {
        "ptr": torch.tensor([0, 2, 5]),
        "batch": torch.tensor([0, 0, 1, 1, 1]),
        "entropy": torch.tensor([2.0, 0.5]),
        "energy": torch.zeros(2),
        "forces": torch.zeros(5, 3),
        "stress": torch.zeros(2, 3, 3),
        "energy_weight": torch.tensor([1.0, 0.0]),
        "forces_weight": torch.tensor([2.0, 0.0]),
        "stress_weight": torch.tensor([0.0, 1.0]),
    }
    predictions = {
        "energy": torch.tensor([2.0, float("nan")]),
        "forces": torch.tensor([[1.0, 2.0, 3.0]] * 2 + [[float("nan")] * 3] * 3),
        "stress": torch.stack(
            (torch.full((3, 3), float("nan")), torch.full((3, 3), 2.0))
        ),
    }
    expected = {
        "train/energy_mae": 2000.0,
        "train/energy_rmse": 2000.0,
        "train/energy_per_atom_mae": 1000.0,
        "train/energy_per_atom_rmse": 1000.0,
        "train/forces_mae": 2000.0,
        "train/forces_rmse": (14.0 / 3) ** 0.5 * 1000,
        "train/stress_mae": 2000.0,
        "train/stress_rmse": 2000.0,
    }
    metrics = SourceMetrics("train", [], properties)
    for _ in range(2):
        for _ in range(3):
            metrics.update(predictions, labels)
        actual = metrics.compute()
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            torch.testing.assert_close(
                actual[key], torch.tensor(value, dtype=torch.float64)
            )
        metrics.reset()


def test_metric_accumulation_precision():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric = SourceMetrics("test", [], ["energy"]).to(device)
    label = {
        "ptr": torch.arange(2, device=device),
        "energy": torch.zeros(1, device=device),
        "energy_weight": torch.ones(1, device=device),
    }
    for value in (1.0e8, 1.0, 1.0):
        metric.update(
            {"energy": torch.tensor([value], dtype=torch.float32, device=device)}, label
        )
    values = metric.compute()
    expected = torch.tensor([1.0e8, 1.0, 1.0], dtype=torch.float64, device=device)
    torch.testing.assert_close(
        values["test/energy_mae"], expected.mean() * 1000, atol=0, rtol=1e-15
    )
    torch.testing.assert_close(
        values["test/energy_rmse"],
        expected.square().mean().sqrt() * 1000,
        atol=0,
        rtol=1e-15,
    )
    metric.reset()
    assert metric.moments.dtype == torch.float64 and not metric.moments.any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "key, shape",
    [
        ("energy", (2,)),
        ("forces", (5, 3)),
        ("stress", (2, 3, 3)),
        ("direct_hessian", (13, 3, 3)),
    ],
)
def test_uncertainty_labels(key, shape, dtype, prepared):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss = UncertaintyLoss([{"type": f"mse_{key}"}]).to(device, dtype)
    normal = WeightedSumLoss([{"type": f"mse_{key}"}])
    pred = {key: torch.ones(shape, device=device, dtype=dtype, requires_grad=True)}
    label = {
        key: torch.zeros(shape, device=device, dtype=dtype),
        "entropy": torch.ones(2, device=device, dtype=dtype),
        f"{key}_weight": torch.zeros(2, device=device, dtype=dtype),
        "batch": torch.tensor([0, 0, 1, 1, 1], device=device),
        "ptr": torch.tensor([0, 2, 5], device=device),
    }
    for present in (False, True):
        label[f"{key}_weight"][1] = float(present)
        loss.zero_grad()
        pred[key].grad = None
        reference = normal(pred, label).detach()
        value = loss(
            pred, prepare_tensor_loss_counts(label, [key]) if prepared else label
        )
        log_sigma = loss.log_sigmas[key]
        torch.testing.assert_close(value, reference + log_sigma * present)
        value.backward()
        torch.testing.assert_close(
            log_sigma.grad, (float(present) - reference).to(dtype)
        )
        assert torch.isfinite(pred[key].grad).all()
        if not present:
            assert not pred[key].grad.any()

    # A zero residual with valid labels must retain the uncertainty regularizer.
    label[key] = pred[key].detach().clone()
    loss.zero_grad()
    value = loss(pred, label)
    torch.testing.assert_close(value, loss.log_sigmas[key].double())
    value.backward()
    torch.testing.assert_close(
        loss.log_sigmas[key].grad, torch.ones_like(loss.log_sigmas[key])
    )


def test_valid_labels_weights_and_distributed_presence(monkeypatch):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert has_valid_labels(
        {
            "entropy": torch.tensor([1.0e-4], dtype=torch.float16, device=device),
            "energy_weight": torch.tensor([1.0e-4], dtype=torch.float16, device=device),
        },
        "energy",
    )
    for key, shape in (
        ("energy", (2,)),
        ("forces", (5, 3)),
        ("stress", (2, 3, 3)),
        ("direct_hessian", (13, 3, 3)),
    ):
        label = {
            key: torch.zeros(shape, device=device),
            "entropy": torch.tensor([1.0, 0.0], device=device),
            f"{key}_weight": torch.tensor([0.0, 1.0], device=device),
            "batch": torch.tensor([0, 0, 1, 1, 1], device=device),
            "ptr": torch.tensor([0, 2, 5], device=device),
        }
        assert not has_valid_labels(label, key)
        label["entropy"].fill_(1)
        assert has_valid_labels(label, key)
        label[f"{key}_weight"].zero_()
        assert not has_valid_labels(label, key)

    def all_reduce(present, op):
        assert present == 0
        assert op == dist.ReduceOp.MAX
        present.fill_(1)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    assert has_valid_labels(label, key)


def _element_weight_inputs():
    pred = {"forces": torch.tensor([[1.0, 0.0, 0.0]] * 3)}
    label = {
        "forces": torch.zeros(3, 3),
        "atomic_numbers": torch.tensor([2, 26, 2]),
        "node_type": torch.tensor([0, 1, 0]),
        "batch": torch.zeros(3, dtype=torch.long),
        "entropy": torch.ones(1),
        "forces_weight": torch.ones(1),
    }
    return pred, label


@pytest.mark.parametrize("objective", [WeightedSumLoss, UncertaintyLoss])
@pytest.mark.parametrize("key", ["He", 2, "2"])
def test_element_overrides_use_atomic_numbers_not_node_indices(objective, key):
    pred, label = _element_weight_inputs()
    pred["forces"].requires_grad_()
    terms = [{"type": "mse_forces", "element_weights": {key: 0.4}}]
    standalone = objective(terms)
    bound = objective(terms, atomic_numbers=[2, 26])
    assert bound.terms[0].options["element_weights"] == [0.4, 1.0]
    assert terms[0]["element_weights"] == {key: 0.4}
    expected = standalone(pred, label)
    del label["atomic_numbers"]
    actual = bound(pred, label)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, pred["forces"])[0],
        torch.autograd.grad(expected, pred["forces"])[0],
    )
    if objective is WeightedSumLoss:
        assert actual.item() == pytest.approx((0.4 + 1.0 + 0.4) / 9)


@pytest.mark.parametrize(
    "weights",
    [
        {"he": 1},
        {"HE": 1},
        {"He": 1, 2: 2},
        {"Fe": 2},
        {"He": -1},
        {"He": float("nan")},
    ],
)
def test_invalid_element_weight_overrides(weights):
    with pytest.raises(ValueError):
        WeightedSumLoss(
            [{"type": "mae_forces", "element_weights": weights}], atomic_numbers=[2]
        )


def test_per_atom_element_weights_follow_node_type_order():
    pred, label = _element_weight_inputs()
    actual = LOSS_FN["mse_forces"](pred, label, element_weights=[2.0, 4.0])
    torch.testing.assert_close(actual, torch.tensor(8.0 / 9.0, dtype=torch.float64))


def test_default_element_weights_are_one():
    pred, label = _element_weight_inputs()
    default = LOSS_FN["mse_forces"](pred, label)
    explicit = LOSS_FN["mse_forces"](pred, label, element_weights=[1.0, 1.0])
    torch.testing.assert_close(default, explicit)


def test_huber_element_weights_scale_loss_not_residual():
    pred, label = _element_weight_inputs()
    actual = LOSS_FN["huber_forces"](
        pred,
        label,
        delta=1.0,
        element_weights=[2.0, 4.0],
    )
    torch.testing.assert_close(actual, torch.tensor(4.0 / 9.0, dtype=torch.float64))


def test_balanced_element_weights_have_weighted_mean_one():
    counts = torch.tensor([12.0, 12.0, 2.0, 1.0])
    mean_losses = torch.tensor([1.0, 4.0, 3.0, 2.0])
    frequencies = counts / counts.sum()
    for alpha in (0.0, 0.5, 1.0):
        weights = balanced_element_weights(counts, mean_losses, alpha=alpha)
        torch.testing.assert_close(
            torch.sum(frequencies * weights),
            torch.tensor(1.0, dtype=weights.dtype),
        )
        assert torch.all((0.25 <= weights) & (weights <= 4.0))
    torch.testing.assert_close(
        balanced_element_weights(counts, mean_losses, alpha=0.0),
        torch.ones(4, dtype=torch.float64),
    )
