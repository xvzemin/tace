"""Shared TACE test data and numerical checks."""

import hashlib
import os
from contextvars import ContextVar
from copy import deepcopy

import lmdb
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.db import connect

from tace.checkpoint import foundations
from tace.dataset.quantity import KeySpecification


def foundation_checkpoint(name):
    if os.getenv("CI", "").lower() in {"true", "1"}:
        path = foundations.CACHE_DIR / foundations.FOUNDATION_FILES[name]
        if not path.is_file():
            pytest.skip(f"{name} is not cached in CI")
        return path
    return foundations.tace_foundations[name]


def radial_schedule(monkeypatch, compact):
    monkeypatch.setattr(
        "tace.execution.memory.STREAM_RADIAL",
        ContextVar("stream_radial", default=compact),
    )


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.digest()


def file_snapshot(directory):
    snapshot = {}
    for path in directory.rglob("*"):
        if path.is_file():
            stat = path.stat()
            snapshot[str(path.relative_to(directory))] = (
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                file_digest(path),
            )
    return snapshot


def reader_keys():
    return KeySpecification(energy="reference_energy", forces="reference_forces")


def write_reader_database(path):
    open_lmdb = lmdb.open

    def open_small_lmdb(*args, **kwargs):
        kwargs["map_size"] = 1 << 20
        return open_lmdb(*args, **kwargs)

    # ASE-LMDB defaults to a 2 TiB map, which expands the file on Windows.
    # Restrict only fixture creation; readers still use the real lmdb.open.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lmdb, "open", open_small_lmdb)
        database = connect(path)

    atoms_list = []
    with database:
        for index, symbols in enumerate(("H2", "O", "HO", "H2O")):
            atoms = Atoms(symbols)
            atoms.positions = np.arange(len(atoms) * 3).reshape(-1, 3) * 0.2
            atoms.info["reference_energy"] = -float(
                np.where(atoms.numbers == 1, 1, 2).sum()
            )
            atoms.arrays["reference_forces"] = np.full((len(atoms), 3), index * 0.1)
            database.write(
                atoms,
                data={
                    "reference_energy": atoms.info["reference_energy"],
                    "reference_forces": atoms.arrays["reference_forces"],
                },
            )
            atoms_list.append(atoms)
    return atoms_list


def time_reverse_features(features: torch.Tensor, irreps) -> torch.Tensor:
    output = features.clone()
    for ir_mul, ir_slice in zip(irreps, irreps.slices()):
        output[..., ir_slice] *= ir_mul.ir.t
    return output


def legacy_linear_state_dict(model):
    """Build the flattened O(3) state stored by released TACE models."""
    from tace.models.linear import IrrepLinear

    state = {name: value.clone() for name, value in model.state_dict().items()}
    for name, module in model.named_modules():
        if not isinstance(module, IrrepLinear) or not module.internal_weights:
            continue
        prefix = name + "." if name else ""
        matrices = [state.pop(f"{prefix}weight.{i}") for i in range(len(module.weight))]
        if matrices:
            state[prefix + "weight"] = torch.cat([w.flatten(-2) for w in matrices], -1)
        else:
            state[prefix + "weight"] = torch.empty(0)
        state[prefix + "linear.weight"] = torch.empty(0)
        state[prefix + "linear.output_mask"] = module.linear.output_mask.clone()
    return state


def make_model(
    interaction="cgtp",
    *,
    mlp_type="mlp_v1",
    node_embedding="element",
    edge_embedding=None,
    scatter_norm=None,
    radial=None,
    short_range=None,
    readout=None,
):
    from tace.checkpoint import create_model
    from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
    from tace.models.spherical.product import PRODUCT
    from tace.utils.precision import configure_model_precision

    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=2,
        num_channel=4,
        Lmax=1,
        lmax=1,
        mmax=1,
        cutoff=4.0,
        mlp_type=mlp_type,
        target_property=["energy", "forces", "stress"],
    )
    config["atomic_basis"].update(type=["cgtp", interaction], num_head=1)
    config["node_embedding"]["type"] = node_embedding
    if interaction != "cgtp" and (
        interaction in PRODUCT or interaction == "nonlinear_ictd"
    ):
        config["atomic_basis"]["type"] = "cgtp"
        config["product_basis"].update(type=interaction, correlation=3)
    if interaction == "nonlinear_ictd":
        config["_target_"] = "tace.models.CartesianTACE"
        config["product_basis"]["type"] = [interaction] * config["num_layers"]
    config["edge_update"]["type"] = "element2"
    if short_range is not None:
        config["short_range"].update(short_range)
    config["radial_basis"]["hidden"] = [4]
    config["radial_basis"]["apply_cutoff"] = False
    if radial is not None:
        config["radial_basis"].update(radial)
    if scatter_norm is not None:
        config["atomic_basis"]["scatter_norm"] = scatter_norm
    if edge_embedding is not None:
        config["edge_embedding"]["type"] = edge_embedding
        config["edge_update"]["type"] = "identity"
    config["readout_emlp"]["hidden"] = [4]
    if readout is not None:
        config["readout_emlp"].update(readout)
    config["scale_shift"].update(
        scale_type="rms_forces",
        shift_type="mean_energy_per_atom",
        scale_trainable=True,
        shift_trainable=True,
    )
    config["fidelity"] = [{"name": "a"}, {"name": "b"}]
    if interaction == "so2":
        config["product_basis"]["nonlinear"] = "bilinear_gate"
    elif interaction == "uv_o2_mag":
        config["parity"] = True
        config["angular_basis"]["magnetic_Lmax"] = 1
        config["fidelity"][0]["magnetic_scale"] = {1: 2.0, 6: 3.0, 8: 4.0}
        config["fidelity"][1]["magnetic_scale"] = {1: 3.0, 6: 4.0, 8: 5.0}
    statistics = [
        {
            "atomic_numbers": [1, 6, 8],
            "atomic_energy": {1: -1.0, 6: -2.0, 8: -3.0},
            "avg_num_neighbors": 2.0,
            "rms_forces": {1: 1.0 + fidelity, 6: 1.5, 8: 2.0 + fidelity},
            "mean_energy_per_atom": {1: 0.3, 6: 0.4, 8: 0.5 + fidelity},
        }
        for fidelity in range(2)
    ]
    model = create_model(config, statistics, ["energy", "forces", "stress"], [])
    return configure_model_precision(
        model,
        torch.float64,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ).eval()
