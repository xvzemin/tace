"""One true graph package, one ASE runner and one bounded CUDA capture."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

pytest.importorskip("ase")

from ase import Atoms

from tace.checkpoint.foundations import FOUNDATION_FILES
from tace.execution.compile import aot
from tace.execution.inference.ase import replay_calculator
from tace.execution.planner import optimize_model as optimize
from tace.interface.ase import TACEAseCalc
from tace.utils.env import ACCELERATION_ENV
from tests.execution.test_tace_plan import graph, make_model
from tests.testing import foundation_checkpoint


def test_compiled_edge_derivative_preserves_independent_structures(monkeypatch):
    from tace.execution.compile.wrapper import FlatTorchModel
    from tace.execution.fusion.edge_forces import FlatEdgeForceModel

    for flag in ACCELERATION_ENV.values():
        monkeypatch.setenv(flag, "0")
    model = aot.as_compile_tensor_model(
        make_model().double().eval().requires_grad_(False)
    )
    keys, outputs = aot.graph_aoti_input_keys(model), model._output_keys()
    data = model.prepare_property_data(graph("cpu"))
    data["lattice"][0, 1, 0] = 0.8
    data["pbc"][1] = False
    direct = FlatTorchModel(model, keys, outputs).eval()
    edges = FlatEdgeForceModel(model, keys, outputs).eval()

    def evaluate(module, graph):
        return dict(
            zip(outputs, module(*(graph[k].clone() for k in keys)), strict=True)
        )

    for n in (6, 1):
        if n == 1:
            for k in (
                "positions",
                "node_type",
                "batch",
                "pbc",
                "lattice",
                "fidelity_idx",
                "total_charge",
                "total_spin",
            ):
                data[k] = data[k][:1]
            data["ptr"] = torch.tensor([0, 1])
            data["edge_index"], data["edge_shifts"] = (
                data["edge_index"][:, :0],
                data["edge_shifts"][:0],
            )
        ref = evaluate(direct, data)
        observed = evaluate(
            edges, data if n == 6 else aot.pad_short_range_graph(data, 1, 1)
        )
        for k, expected in ref.items():
            torch.testing.assert_close(
                observed[k][: len(expected)], expected, atol=1e-10, rtol=1e-9
            )


@pytest.fixture(params=tuple(FOUNDATION_FILES))
def frozen_release(request, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA release schedules")
    path = foundation_checkpoint(request.param)
    for flag in ACCELERATION_ENV.values():
        monkeypatch.setenv(flag, "0")
    monkeypatch.delenv("TACE_EXECUTION", raising=False)
    for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
        previous = backend.allow_tf32
        request.addfinalizer(lambda b=backend, v=previous: setattr(b, "allow_tf32", v))
    return path


@pytest.mark.parametrize(
    "dtype, matmul", [("float32", "ieee"), ("float32", "tf32"), ("float64", "ieee")]
)
def test_frozen_ase_energy_forces_stress(frozen_release, monkeypatch, dtype, matmul):
    calc = TACEAseCalc(
        frozen_release,
        device="cuda",
        dtype=dtype,
        matmul=matmul,
        enable_eqx=True,
        execution="eager",
        neighborlist_backend="ase",
        target_property=["energy", "forces", "stress"],
    )
    initial = calc.model
    assert not hasattr(initial, "execution_plan")
    atoms = Atoms(
        "FeNiO",
        positions=[(0, 0, 0), (1.6, 1.7, 1.5), (0.4, 1.5, 1.9)],
        pbc=True,
        cell=[5.1, 4.4, 5.5],
    )
    other = atoms[[2, 0, 1]]
    other.set_cell([4.7, 6.1, 5.2], scale_atoms=True)
    structures = [atoms, other, Atoms("Fe", cell=[12] * 3, pbc=True)]

    def predictions():
        values = []
        for frame in structures:
            calc.calculate(frame)
            values.append(
                tuple(np.array(calc.results[k]) for k in ("energy", "forces", "stress"))
            )
        return values

    reference = predictions()
    from tace import optimize as prepare

    calc = TACEAseCalc(
        frozen_release,
        device="cuda",
        dtype=dtype,
        matmul=matmul,
        enable_eqx=True,
        execution="auto",
        neighborlist_backend="ase",
        target_property=["energy", "forces", "stress"],
    )
    fast = calc.model
    assert fast._frozen_force_model and fast is not initial
    assert torch.backends.cuda.matmul.allow_tf32 == (matmul == "tf32")
    assert fast.get_model_dtype() == getattr(torch, dtype)
    if matmul == "tf32":
        for actual, expected in zip(predictions(), reference, strict=True):
            for value, ref, tol in zip(
                actual, expected, (0.02, 0.04, 0.002), strict=True
            ):
                np.testing.assert_allclose(value, ref, atol=tol, rtol=0.002)
        return
    from tace.scripts.export_lammps import select_backend

    assert select_backend("auto", initial, "cuda") == "optimized-throughput"
    assert fast.execution_plan.backend == "cuda"
    assert next(fast.parameters()).data_ptr() != next(initial.parameters()).data_ptr()
    assert optimize(fast, frozen=True) is fast
    with pytest.raises(ValueError, match="Frozen inference"):
        optimize(fast, task="training", frozen=True)
    assert prepare(calc.model) is fast
    results = [predictions()]
    rep = fast.readout_fn.representation
    if fast.execution_plan.schedule == "tace_l" and rep.group_radial_rows:
        from tace.execution.fusion.quadratic.element import TaceLElementLinear

        layers = [m for m in rep.modules() if isinstance(m, TaceLElementLinear)]
        assert layers
        for layer in layers:
            table, _ = layer.force_tables()
            storage = table.untyped_storage().data_ptr()
            assert all(w.untyped_storage().data_ptr() == storage for w in layer.weight)

    from tace.execution.inference.torch import ReplayPotential

    data = graph("cuda")
    bound = ReplayPotential(fast).fixed_topology(data)
    data["positions"][1, 0] += 0.002
    data["lattice"][0, 0, 0] += 0.01
    expected = initial(data)
    data["edge_index"].zero_()
    observed = bound(data["positions"], data["lattice"])
    for key, atol in (("energy", 3e-5), ("forces", 3e-4), ("stress", 3e-6)):
        torch.testing.assert_close(observed[key], expected[key], atol=atol, rtol=2e-5)
    del bound
    # Exercise the degree-major layout and both species schedules. The
    # second pass changes element counts without changing graph capacity.
    from tace.dataset.graph import GraphBatch, from_atoms
    from tace.dataset.quantity import KeySpecification

    frame = atoms.repeat((3, 3, 3))
    sample = from_atoms(
        initial.get_torch_element(),
        frame,
        initial.get_cutoff(),
        KeySpecification(),
        list(initial.get_target_property()),
        [],
        training=False,
        neighborlist_backend="ase",
    )
    batch = GraphBatch.from_graphs([sample]).to("cuda").copy()
    replay = ReplayPotential(fast)
    bound = replay.fixed_topology(batch)
    for fixed in (True, False):
        if not fixed:
            batch["atomic_numbers"][::5] = 8
        expected = initial(dict(batch, positions=batch["positions"].detach()))
        outputs = [replay(batch)]
        if fixed:
            outputs.append(bound(batch["positions"], batch["lattice"]))
            program = replay.program
        else:
            assert replay.program is program and program is not None
        for observed in outputs:
            for key, atol in (("energy", 3e-5), ("forces", 3e-4), ("stress", 3e-6)):
                torch.testing.assert_close(
                    observed[key], expected[key], atol=atol, rtol=2e-5
                )
    del bound, replay
    if hasattr(rep, "projection_edge_limit"):
        monkeypatch.setattr(rep, "projection_edge_limit", 0)
        results.append(predictions())

    calc.model = ReplayPotential(fast)
    results.append(predictions())
    assert calc.model.program is not None
    for result in results:
        for frame, pred, expected in zip(structures, result, reference, strict=True):
            for actual, wanted, atol in zip(
                pred, expected, (1e-5 * len(frame), 3e-4, 3e-6), strict=True
            ):
                np.testing.assert_allclose(actual, wanted, atol=atol, rtol=2e-5)


def test_frozen_torchsim_keeps_independent_systems(frozen_release):
    pytest.importorskip("torch_sim")
    from torch_sim.io import atoms_to_state

    from tace.execution.inference.torch import ReplayPotential
    from tace.interface.torchsim import TACETorchSimCalc

    frame = Atoms(
        "FeNiO",
        positions=[(0, 0, 0), (1.6, 1.7, 1.5), (0.4, 1.5, 1.9)],
        cell=[5.1, 4.4, 5.5],
        pbc=True,
    )
    other = frame[[2, 0]]
    other.set_cell([5.7, 4.6, 5.1], scale_atoms=True)
    state = atoms_to_state(
        [frame, other], device=torch.device("cuda"), dtype=torch.float64
    )
    calc = TACETorchSimCalc(
        frozen_release, device="cuda", matmul="ieee", enable_eqx=True, execution="eager"
    )
    assert not hasattr(calc.model, "execution_plan")
    original = calc(state)
    calc = TACETorchSimCalc(
        frozen_release, device="cuda", matmul="ieee", enable_eqx=True, execution="auto"
    )
    assert calc.model._frozen_force_model
    result = calc(state)
    assert result["energy"].shape == (2,)
    for key, atol in (("energy", 3e-5), ("forces", 3e-4), ("stress", 3e-6)):
        torch.testing.assert_close(result[key], original[key], atol=atol, rtol=2e-5)

    fast = calc.model
    assert fast.trial is not None
    for _ in range(9):
        current = calc(state)
        torch.cuda.synchronize()
    assert fast.trial.times is not None
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(current[key], original[key], atol=3e-5, rtol=2e-5)
    replay = ReplayPotential(fast)
    calc.model = replay
    first = calc(state)
    saved = {k: v.clone() for k, v in first.items()}
    captured = replay.program
    assert captured is not None
    for frames in (
        [frame, other],
        [frame, Atoms("Fe", cell=[12] * 3, pbc=True)],
        [Atoms("Ni", cell=[12] * 3, pbc=True)],
    ):
        moved = atoms_to_state(frames, device=torch.device("cuda"), dtype=torch.float64)
        moved.positions[0, 0] += 0.13
        calc.model = fast
        expected = calc(moved)
        calc.model = replay
        observed = calc(moved)
        for key, atol in (("energy", 3e-5), ("forces", 3e-4), ("stress", 3e-6)):
            torch.testing.assert_close(
                observed[key], expected[key], atol=atol, rtol=2e-5
            )
            torch.testing.assert_close(first[key], saved[key], atol=0, rtol=0)
    assert replay.program is captured
    if frozen_release.stem == "TACE-OAM-7M":
        data = graph("cuda")
        expected = fast(dict(data))
        assert not data["positions"].requires_grad
        previous_trial = fast.trial
        for _ in range(6):
            actual = fast(dict(data))
        assert fast.trial is not previous_trial
        assert fast.trial.runner.program is not None
        torch.testing.assert_close(actual, expected, atol=3e-4, rtol=2e-5)
        calls = []
        with fast.register_forward_hook(lambda m, args, out: calls.append(m)):
            fast(dict(data, positions=data["positions"].clone()))
        assert calls == [fast]
        data["atomic_numbers"] = data["batch"].new_tensor(fast.get_atomic_numbers())[
            data.pop("node_type")
        ]
        raw = ReplayPotential(fast)
        result = raw(data)
        assert raw.program is not None
        for key, atol in (("energy", 3e-5), ("forces", 3e-4), ("stress", 3e-6)):
            torch.testing.assert_close(result[key], expected[key], atol=atol, rtol=2e-5)


def test_frozen_alchemi_derivatives(frozen_release):
    pytest.importorskip("nvalchemi")
    from ase.neighborlist import neighbor_list
    from nvalchemi.data import AtomicData, Batch

    from tace.interface.nvalchemi import TACEWrapper

    frames = []
    for distance in (1.7, 2.1):
        atoms = Atoms(
            "FeNi", positions=[(0, 0, 0), (1, distance, 0)], cell=[5] * 3, pbc=True
        )
        frame = AtomicData.from_atoms(atoms, device="cuda", dtype=torch.float64)
        i, j, shifts = neighbor_list("ijS", atoms, 6.0)
        frame.neighbor_list = torch.as_tensor(np.stack([i, j], axis=1), device="cuda")
        frame.neighbor_list_shifts = torch.as_tensor(shifts, device="cuda")
        frames.append(frame)
    batch = Batch.from_data_list(frames)
    values = []
    for mode in ("eager", "auto"):
        wrapper = TACEWrapper.from_checkpoint(
            frozen_release, device="cuda", enable_eqx=True, execution=mode
        )
        assert bool(wrapper.model_config.autograd_outputs) == (mode == "eager")
        wrapper.set_config("active_outputs", {"energy", "forces", "stress"})
        with torch.no_grad():
            values.append(wrapper(batch))
    assert not batch.positions.requires_grad
    for key, atol in (("energy", 3e-5), ("forces", 3e-4), ("stress", 3e-6)):
        torch.testing.assert_close(values[0][key], values[1][key], atol=atol, rtol=2e-5)


def test_replay_factory_never_reloads_an_existing_model():
    with pytest.raises(TypeError, match="path"):
        replay_calculator(torch.nn.Identity())
    with pytest.raises(RuntimeError, match="requires an NVIDIA CUDA device"):
        replay_calculator("potential.pt2", device="cpu")


def test_default_graph_loader_still_uses_default_runner(monkeypatch):
    loads = []

    class Stub:
        def get_metadata(self):
            return {}

    def loader(*args, **kwargs):
        loads.append((args, kwargs))
        return Stub()

    monkeypatch.setattr(aot, "import_custom_ops_libs", lambda *_: None)
    monkeypatch.setattr(torch._inductor, "aoti_load_package", loader)
    with pytest.raises(ValueError, match="not a TACE"):
        aot.load_aotinductor("example.pt2", "cpu")
    assert loads == [(("example.pt2",), {})]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AOTI replay")
def test_batched_aoti_replays_changed_edges_and_returns_real_nodes(
    tmp_path, monkeypatch
):
    from tace import load_tace
    from tace.execution.fusion.edge_forces import FlatEdgeForceModel
    from tace.execution.inference.torch import load_replay

    for flag in ACCELERATION_ENV.values():
        monkeypatch.setenv(flag, "0")
    model = make_model().float().eval().requires_grad_(False).cuda()
    first = graph("cuda")
    path = aot.export_graph(
        model,
        tmp_path / "local.pt2",
        first,
        fixed_shapes=False,
        flat_model_type=FlatEdgeForceModel,
    )
    tf32 = torch.backends.cuda.matmul.allow_tf32
    override = "ieee" if tf32 else "tf32"
    monkeypatch.setenv("TACE_USE_TF32", str(int(tf32)))
    potential = load_replay(path, matmul=override)
    assert load_tace(potential, dtype="float64", matmul=override) is potential
    assert potential.get_model_dtype() == torch.float32
    assert torch.backends.cuda.matmul.allow_tf32 == tf32
    reference = aot.as_compile_tensor_model(model)
    runner = potential.compiled_model
    assert runner._can_stage(first)
    assert not runner._can_stage(dict(first, edge_index=first["edge_index"].int()))
    monkeypatch.setattr(
        runner, "_direct", lambda _: pytest.fail("unexpected replay miss")
    )
    result = potential(first)
    captured = runner.program
    assert captured is not None
    saved = {k: result[k].clone() for k in potential.output_keys}

    for n, e, ptr in ((4, 4, [0, 3, 4]), (1, 0, [0, 1]), (6, 12, [0, 3, 6])):
        changed = dict(first)
        for k in ("positions", "node_type", "batch"):
            changed[k] = first[k][:n].clone()
        changed["positions"][0, 1] += 0.31
        changed["node_type"] = 1 - changed["node_type"]
        changed["edge_index"] = first["edge_index"][:, :e].contiguous()
        changed["edge_shifts"] = first["edge_shifts"][:e]
        for k in ("lattice", "pbc", "fidelity_idx"):
            changed[k] = first[k][: len(ptr) - 1].clone()
        changed["lattice"][0, 1, 0] = 0.4
        changed["pbc"][-1] = False
        changed["ptr"] = first["ptr"].new_tensor(ptr)
        observed, expected = potential(changed), reference(dict(changed))
        for k in potential.output_keys:
            torch.testing.assert_close(observed[k], expected[k], atol=3e-5, rtol=4e-4)
            torch.testing.assert_close(result[k], saved[k], atol=0, rtol=0)
        assert runner.program is captured


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AOTI replay")
def test_ase_aoti_one_runner_changing_topology(tmp_path, monkeypatch):
    for flag in ACCELERATION_ENV.values():
        monkeypatch.setenv(flag, "0")
    native = make_model().eval().cuda()
    model = optimize(native, task="inference", backend="cuda")
    sample = graph("cuda")
    for key in ("positions", "node_type", "batch"):
        sample[key] = sample[key][:3].contiguous()
    for key in ("lattice", "pbc", "fidelity_idx"):
        sample[key] = sample[key][:1].contiguous()
    sample["ptr"] = sample["ptr"][:2].contiguous()
    sample["edge_index"] = sample["edge_index"][:, :6].contiguous()
    sample["edge_shifts"] = sample["edge_shifts"][:6].contiguous()
    path = aot.export_aotinductor(
        model, tmp_path / "ase-regional.pt2", sample_data=sample
    )
    reference = TACEAseCalc(native, device="cuda", neighborlist_backend="ase")

    original_load = torch._inductor.aoti_load_package
    loads, calls = [], []

    class Probe:
        def __init__(self, real):
            self.real = real

        def get_metadata(self):
            return self.real.get_metadata()

        def __call__(self, *tensors):
            calls.append(len(tensors))
            return self.real(*tensors)

    def tracked_load(*args, **kwargs):
        loads.append(kwargs.copy())
        return Probe(original_load(*args, **kwargs))

    monkeypatch.setattr(torch._inductor, "aoti_load_package", tracked_load)
    calc = replay_calculator(path, device="cuda", neighborlist_backend="ase")
    runner = calc.model.compiled_model
    assert len(loads) == 1 and loads[0]["run_single_threaded"] and calls == []

    first = Atoms(
        numbers=[1, 8, 1, 8],
        positions=[[0.0, 0.1, 0.2], [2.4, 0.2, 0.3], [4.8, 0.5, 0.2], [7.2, 0.1, 0.4]],
        cell=[15.0, 11.0, 12.0],
        pbc=True,
    )
    swapped = first.copy()
    swapped.positions[[1, 2]] = swapped.positions[[2, 1]]
    expanded = swapped.copy()
    expanded += Atoms("H", positions=[[9.7, 0.2, 0.3]])
    denser = first.copy()
    denser.positions[2, 0] = 3.6

    def efs(atoms, calculator):
        atoms = atoms.copy()
        atoms.calc = calculator
        return dict(
            energy=atoms.get_potential_energy(),
            forces=atoms.get_forces(),
            stress=atoms.get_stress(voigt=False),
        )

    first_edges = None
    errors = []
    for ix, (atoms, expected_calls) in enumerate(
        ((first, 2), (swapped, 2), (expanded, 3), (denser, 4), (first, 4))
    ):
        expected, actual = efs(atoms, reference), efs(atoms, calc)
        for k in expected:
            np.testing.assert_allclose(actual[k], expected[k], atol=3e-5, rtol=4e-4)
        errors.append({k: float(np.abs(actual[k] - expected[k]).max()) for k in actual})
        assert len(loads) == 1 and len(calls) == expected_calls
        if ix == 0:
            recorded = runner.replay
            first_edges = recorded.inputs[runner.edge_index].clone()
        else:
            assert runner.replay is recorded
        if ix == 1:
            current_edges = recorded.inputs[runner.edge_index]
            assert current_edges.shape == first_edges.shape and not torch.equal(
                first_edges, current_edges
            )
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(ValueError),
    ):
        runner(*recorded.inputs)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(ValueError):
            executor.submit(runner, *recorded.inputs).result(timeout=10)
    small = list(recorded.inputs)
    for setting in (torch.backends.cuda.matmul, torch.backends.cudnn):
        previous = setting.allow_tf32
        try:
            setting.allow_tf32 = not previous
            calc.reset()
            replayed = efs(first, calc)
            for key in actual:
                np.testing.assert_allclose(
                    replayed[key], actual[key], atol=3e-5, rtol=4e-4
                )
            assert setting.allow_tf32 != previous
        finally:
            setting.allow_tf32 = previous
    assert recorded.context is runner.context
    small[runner.positions] = small[runner.positions][:1]
    with pytest.raises(ValueError, match="at least two atoms"):
        runner(*small)
    assert (
        len(calls) == 4 and runner.get_metadata()["tace_format"] == aot.TACE_AOTI_FORMAT
    )
    (tmp_path / "ase-report.json").write_text(
        json.dumps(dict(loads=loads, raw_calls=len(calls), errors=errors), indent=2)
    )
