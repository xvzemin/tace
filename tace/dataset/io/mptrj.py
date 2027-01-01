################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Materials Project trajectories from the original JSON or a local ASE export."""

import numpy as np
from ase.data import atomic_numbers
from ase.units import GPa

from .base import DatasetReader
from .records import AtomicRecord


class MPtrjReader(DatasetReader):
    name = "MPtrj"
    fidelity = "sAlex_MPtrj"
    formats = {".json": "mptrj", ".xyz": "ase", ".extxyz": "ase"}

    def sources(self):
        path = self.base / "train/mptraj_all.xyz"
        if not self.prefer_local or not path.is_file():
            path = self.release(
                "train/MPtrj_2022.9_full.json",
                "https://ndownloader.figshare.com/files/41619375",
                "50ead5f27f9a4f6beb7564c4188f1e9f",
            )
        return {"MPtrj": self.source(train=str(path))}


class MPtrjSource:
    """Stream by material, preserving raw total energies and ASE stress units."""

    def __init__(self, path):
        self.path = path

    def close(self):
        """Files are scoped to the iterator."""

    def iter_records(self):
        try:
            import ijson
        except ImportError as exc:
            raise ImportError(
                "Reading MPtrj JSON requires pip install 'tace[mptrj]'"
            ) from exc

        with open(self.path, "rb") as stream:
            for _, frames in ijson.kvitems(stream, "", use_float=True):
                for frame in frames.values():
                    crystal = frame["structure"]
                    sites = crystal["sites"]
                    species = [site["species"][0]["element"] for site in sites]
                    yield AtomicRecord(
                        numbers=np.array(
                            [atomic_numbers[s] for s in species], dtype=np.int64
                        ),
                        positions=np.array(
                            [site["xyz"] for site in sites], dtype=np.float64
                        ),
                        cell=np.array(crystal["lattice"]["matrix"], dtype=np.float64),
                        pbc=np.ones(3, dtype=bool),
                        results={
                            "energy": frame["uncorrected_total_energy"],
                            "forces": np.array(frame["force"], dtype=np.float64),
                            "stress": -0.1
                            * GPa
                            * np.asarray(frame["stress"], dtype=np.float64),
                        },
                    )
