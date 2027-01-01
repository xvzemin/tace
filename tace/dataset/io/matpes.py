################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""MatPES 2025.3 PBE and r²SCAN structures from the original Parquet files."""

import numpy as np
from ase.data import atomic_numbers
from ase.stress import voigt_6_to_full_3x3_stress
from ase.units import GPa

from .base import DatasetReader
from .records import AtomicRecord

VERSION = "2025.3"
URL = f"https://huggingface.co/datasets/materialyze/matpes/resolve/v{VERSION}"
SHA256 = {
    "pbe/train.parquet": "91b2c484f3b5bb21701a9d0ffc7015bd622e80640a5ce54c7864f5b67d3685ac",
    "pbe/validation.parquet": "b07ba9e0701a47b70398c9425b476b53bdd5bf1f76d76a83be8e904ffd20a436",
    "pbe/test.parquet": "a9417b694f46bffce0d29c7f92332ad5d4db500b667d841e4451d1d5f6935d10",
    "r2scan/train.parquet": "931fe6e0938d525c6dbf73948fb6b8c2be9f6d1081c0619c4fa35c14f182a6ad",
    "r2scan/validation.parquet": "dab4ca242206253e90c78935c24d31e8d9b00a7a85c7b6e2441f1508afa13f7a",
    "r2scan/test.parquet": "f7c10736b130465d0b8bcb8052a4ab7941d2ba6cc54ff07673260e60e9b89137",
    "atoms/pbe.parquet": "2f46291d2bfabcd6287892b4e83bea1db7b2a10f8c2b1e9a618fadf8f9c3c09f",
    "atoms/r2scan.parquet": "4ddf470f7f29d445079b2fa2bcdf531dc70055db449cf397e2834ab0f28d5497",
}
COLUMNS = [
    "matpes_id",
    "functional",
    "lattice",
    "pbc",
    "species",
    "positions",
    "energy",
    "forces",
    "stress",
    "magmoms",
]


class MatPESReader(DatasetReader):
    """Keep the two functionals separate and reserve the official test splits."""

    name = "MatPES"
    formats = {".parquet": "matpes"}

    def sources(self):
        paths = {
            name: str(self.release(f"{VERSION}/{name}", f"{URL}/{name}", sha256=digest))
            for name, digest in SHA256.items()
        }
        return {
            f"matpes_{xc}": self.source(
                fidelity=f"matpes_{xc}",
                train=paths[f"{xc}/train.parquet"],
                valid=paths[f"{xc}/validation.parquet"],
            )
            for xc in ("pbe", "r2scan")
        }


class MatPESSource:
    """Stream one official split without converting it to a second file format."""

    def __init__(self, path):
        self.path = path

    def close(self):
        """The iterator owns the Parquet file."""

    def iter_records(self):
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                "Reading MatPES Parquet requires pip install 'tace[matpes]'"
            ) from exc

        with pq.ParquetFile(self.path) as data:
            for batch in data.iter_batches(batch_size=1024, columns=COLUMNS):
                for row in batch.to_pylist():
                    yield matpes_record(row)


def matpes_record(row):
    """Convert VASP stress from compression-positive kbar to ASE eV/Å³."""
    cell = np.asarray(row["lattice"], dtype=np.float64).reshape(3, 3)
    stress = -0.1 * GPa * voigt_6_to_full_3x3_stress(np.asarray(row["stress"]))
    results = {
        "energy": row["energy"],
        "forces": np.asarray(row["forces"], dtype=np.float64),
        "stress": stress,
    }
    if row["magmoms"] is not None:
        # Converged collinear moments are labels, not the input VASP MAGMOM.
        results["magmoms"] = np.asarray(row["magmoms"], dtype=np.float64)
    return AtomicRecord(
        numbers=np.array([atomic_numbers[s] for s in row["species"]], dtype=np.int64),
        positions=np.asarray(row["positions"], dtype=np.float64),
        cell=cell,
        pbc=np.asarray(row["pbc"], dtype=bool),
        results=results,
        info={
            "matpes_id": row["matpes_id"],
            "functional": row["functional"],
            "virials": -stress * abs(np.linalg.det(cell)),
        },
    )
