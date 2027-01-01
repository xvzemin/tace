################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Read OC22 S2EF-Total LMDB values without importing PyG."""

import io
import pickle
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import torch

from .base import OCP, DatasetReader
from .records import AtomicRecord


class OC22Reader(DatasetReader):
    name = "OC22"
    fidelity = "oc22"
    keys = {"stress": None}
    formats = {".lmdb": "oc22"}

    def sources(self):
        name = "s2ef_total_train_val_test_lmdbs"
        path = (
            self.release(
                f"s2ef/{name}.tar.gz",
                f"{OCP}/oc22/{name}.tar.gz",
                "ebea523c6f8d61248a37b4dd660b11e6",
            )
            / name
            / "data/oc22/s2ef-total"
        )
        return {
            "oc22": self.source(train=str(path / "train")),
            "oc22_val_id": self.source(valid=str(path / "val_id")),
            "oc22_val_ood": self.source(valid=str(path / "val_ood")),
        }


def tensor_storage(payload):
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


class OC22Record(pickle.Unpickler):
    """Allow only the data containers and tensor constructors in the release."""

    def find_class(self, module, name):
        if module == "torch_geometric.data.data" and name in (
            "Data",
            "DataEdgeAttr",
            "DataTensorAttr",
        ):
            return SimpleNamespace
        if module == "torch_geometric.data.storage" and name == "GlobalStorage":
            return SimpleNamespace
        if module == "torch.storage" and name == "_load_from_bytes":
            return tensor_storage
        if module == "torch._utils" and name in (
            "_rebuild_tensor_v2",
            "_rebuild_tensor",
        ):
            return getattr(torch._utils, name)
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "numpy" and name == "dtype":
            return np.dtype
        if (
            module in ("numpy.core.multiarray", "numpy._core.multiarray")
            and name == "scalar"
        ):
            return np.core.multiarray.scalar
        raise pickle.UnpicklingError(f"Unexpected OC22 field type: {module}.{name}")


def oc22_record(payload):
    """Read total energy, unconstrained forces and the explicit atom mask."""
    data = OC22Record(io.BytesIO(payload)).load()
    if isinstance(data, SimpleNamespace):
        data = data._store._mapping if hasattr(data, "_store") else vars(data)
    arrays = {"fixed": np.asarray(data["fixed"])}
    if "tags" in data:
        arrays["tags"] = np.asarray(data["tags"])
    return AtomicRecord(
        numbers=np.asarray(data["atomic_numbers"], dtype=np.int64),
        positions=np.asarray(data["pos"], dtype=np.float64),
        cell=np.asarray(data["cell"], dtype=np.float64).reshape(3, 3),
        pbc=np.asarray(data.get("pbc", [True] * 3), dtype=bool).reshape(3),
        arrays=arrays,
        results={
            "energy": np.asarray(data["y"]).item(),
            "forces": np.asarray(data["force"], dtype=np.float64),
        },
    )
