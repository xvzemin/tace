"""Inverse-power lattice sums and end-to-end latent multipole exchange."""

import math
from copy import deepcopy

import pytest
import torch
from ase import Atoms

from tace.checkpoint import create_model
from tace.dataset.element import build_element_lookup
from tace.dataset.graph import GraphBatch, from_atoms
from tace.dataset.quantity import KeySpecification
from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
from tace.models.spherical.llr import LatentLongRange


def test_reciprocal_multipoles(double_precision):
    cfg = deepcopy(DEFAULT_MODEL_CONFIG)
    cfg.update(cutoff=6.0, num_channel=2, lmax=2)
    cfg["long_range"]["llr"]["powers"] = [1, 7.5]
    module = LatentLongRange("2x0e", cfg)
    cell = torch.tensor([[7.0, 0.2, 0.5], [0.1, 6.5, 0.7], [1.0, 0.0, 7.4]])
    x = torch.tensor([[0.25, 0.40, 0.36], [-0.17, -0.87, 0.49]])
    data = dict(
        positions=x,
        lattice=cell[None],
        ptr=torch.tensor([0, 2]),
        batch=torch.zeros(2, dtype=torch.long),
    )
    module.prepare(data)
    c, s, even, odd, _ = module.reciprocal_geometry(data)
    actual = (c[:, 0] * c[:, 1] + s[:, 0] * s[:, 1]) @ even + (
        s[:, 1] * c[:, 0] - c[:, 1] * s[:, 0]
    ) @ odd
    delta = (x[1] - x[0]) * module.alpha
    cell = cell * module.alpha
    images = torch.cartesian_prod(*[torch.arange(-14.0, 15.0)] * 3)
    k = 2 * math.pi * images[images.ne(0).any(-1)] @ cell.inverse().T
    k2 = k.square().sum(-1)
    coulomb = (4 * math.pi * (-k2 / 4).exp() * (k @ delta).cos() / k2).sum()
    torch.testing.assert_close(actual[0], coulomb / cell.det(), atol=1e-12, rtol=0)
    # The nonintegral power is absolutely summable, including odd and trace blocks.
    direct = module.kernel(delta + images @ cell).sum(0)
    torch.testing.assert_close(actual[9:], direct[9:], atol=9e-10, rtol=0)


@pytest.mark.parametrize("cluster_cutoff", [None, 4.5])
def test_llr_mixed_boundaries_and_gradients(double_precision, cluster_cutoff):
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(cutoff=4.0, num_channel=4, lmax=2, Lmax=2)
    config["scale_shift"]["enable"] = False
    config["long_range"]["llr"].update(
        enable=True, num_updates=2, cluster_cutoff=cluster_cutoff
    )
    properties = ["energy", "forces", "stress"]
    config["target_property"] = properties
    stats = [dict(atomic_numbers=[1], avg_num_neighbors=2.0, atomic_energy={1: 0.0})]
    model = create_model(config, stats, properties, []).double().train()
    cell = [[5.0, 0.3, 0.2], [0.4, 4.8, 0.6], [0.6, 0, 4.2]]
    crystal = Atoms("H2", positions=[[0, 0, 0], [1.1, 0.2, 0.5]], cell=cell, pbc=True)
    molecule = Atoms("H2", positions=[[0, 0, 0], [5.2, 0.1, 0.2]], cell=cell)

    def predict(*frames):
        graphs = [
            from_atoms(
                build_element_lookup([1]),
                atoms,
                4.0,
                KeySpecification(),
                properties,
                [],
                training=False,
                neighborlist_backend="ase",
            )
            for atoms in frames
        ]
        return model(GraphBatch.from_graphs(graphs))

    mixed = predict(molecule, crystal, Atoms("H"))
    assert mixed["energy"][2] == 0
    assert mixed["forces"][0].norm() > 0
    loss = sum(mixed[k].square().sum() for k in properties)
    loss.backward()
    for parameter in model.readout_fn.llr.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all()
    model.eval()
    double = predict(crystal.repeat((2, 1, 1)))
    torch.testing.assert_close(double["energy"][0], mixed["energy"][1] * 2)
    torch.testing.assert_close(double["forces"], mixed["forces"][2:4].repeat(2, 1))
    torch.testing.assert_close(double["stress"][0], mixed["stress"][1])
    base = mixed["energy"][0]
    torch.testing.assert_close(predict(molecule)["energy"][0], base)
    molecule.info["total_spin"] = 1
    singlet = predict(molecule)["energy"][0]
    assert not torch.isclose(singlet, base)
    molecule.info["total_charge"] = 1
    assert not torch.isclose(predict(molecule)["energy"][0], singlet)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA multipole replay")
def test_molecular_replay_changes_structure_counts_and_weights():
    from tace.execution.planner import prepare
    from tace.training.loss import NormalLoss

    cfg = deepcopy(DEFAULT_MODEL_CONFIG)
    cfg.update(cutoff=4.0, num_channel=16, lmax=2, Lmax=2)
    cfg["scale_shift"]["enable"] = False
    cfg["edge_update"]["type"] = "element2"
    cfg["radial_basis"].update(apply_cutoff=False, mlp_norm="layer_norm")
    cfg["atomic_basis"].update(scatter_norm="cutoff", nonlinear=None)
    cfg["layer_norm"].update(
        pre_norm_type="merge_rms_norm", final_norm_type="merge_rms_norm"
    )
    cfg["product_basis"].update(type="nl_cgtp", agnostic=True, correlation=2)
    cfg["long_range"]["llr"]["enable"] = True
    properties = ["energy", "forces"]
    stats = [dict(atomic_numbers=[1], avg_num_neighbors=3.0, atomic_energy={1: 0.0})]
    torch.manual_seed(42)
    model = (
        create_model(cfg, stats, properties, [], execution="eager")
        .float()
        .cuda()
        .train()
    )
    fast = prepare(model, execution="fused")
    assert model.state_dict().keys() == fast.state_dict().keys()
    objective = NormalLoss(properties, ["mae_energy_per_atom", "l2mae_forces"], [1, 1])
    params = tuple(p for p in model.parameters() if p.requires_grad)
    grid = torch.cartesian_prod(*(torch.arange(3) for _ in range(3))).float() * 1.25
    graphs = [
        from_atoms(
            build_element_lookup([1]),
            Atoms("H" * n, positions=(grid[:n] + 0.1 * torch.rand(n, 3)).numpy()),
            4.0,
            KeySpecification(),
            properties,
            [],
            neighborlist_backend="ase",
        )
        for n in (1, 8, 7, 9, 8, 7, 9)
    ]
    for step, frames in enumerate((graphs, graphs[:-2] + graphs[-1:], graphs[::-1])):
        batch = GraphBatch.from_graphs(frames, exclude_keys=["fidelity_idx"]).to("cuda")
        batch["source_idx"] = torch.zeros_like(batch.energy, dtype=torch.long)
        batch.energy_weight.fill_(1)
        batch.forces_weight.fill_(1)
        batch.forces_weight[1] = 0
        batch.total_charge[2] = step
        batch.total_spin[2] = 1 + step
        batch.energy.normal_()
        batch.forces.normal_()
        expected = model(batch)
        ref = torch.autograd.grad(objective(expected, batch), params, allow_unused=True)
        out, loss = fast.forward_loss(batch, objective)
        gradients = torch.autograd.grad(loss, params, allow_unused=True)
        if step:
            assert fast.step.graph is not None
        for key in properties:
            torch.testing.assert_close(out[key], expected[key], atol=2e-4, rtol=2e-4)
        for p, actual, target in zip(params, gradients, ref, strict=True):
            torch.testing.assert_close(actual, target, atol=2e-4, rtol=2e-4)
            if target is not None:
                with torch.no_grad():
                    p.add_(target, alpha=-1e-5)
