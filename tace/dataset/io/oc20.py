################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""OC20 S2EF trajectories. The ASE-LMDB releases use the ordinary database reader."""

import re
from itertools import islice
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers
from ase.io.formats import open_with_compression

from .base import OCP, DatasetReader
from .records import AtomicRecord

HEADER = re.compile(
    rb'Lattice="([^"]+)" Properties=species:S:1:pos:R:3:move_mask:L:1:tags:I:1:forces:R:3'
    rb' energy=(\S+) free_energy=(\S+) pbc="([TF]) ([TF]) ([TF])"'
)
NUMBERS = {symbol.encode(): z for symbol, z in atomic_numbers.items()}
FIXED = {b"T": False, b"F": True}


def oc20_files(rattled):
    """Keep the four validation sets independent of the selected training draws."""
    files = [
        ("20M", "s2ef_train_20M.tar", "863bc983245ffc0285305a1850e19cf7"),
        ("MD", "s2ef_md.tar", "9fed845aaab8fb4bf85e3a8db57796e0"),
        (
            "mAds",
            "oc20mAds/oc20_multiads_train.tar.gz",
            "6435960ba5ad1a7c949bd2f2b51825bc",
        ),
        ("Slabs", "oc20/oc20_slabs.tar.gz", "f047cbd515f213d0b0925704abbb7ae5"),
    ]
    if rattled:
        files.append(
            ("Rattled", "s2ef_rattled.tar", "40431149b27b64ce1fb40cac4e2e064b")
        )
    for directory, remote, md5 in files:
        yield "oc20_" + directory.lower(), "train", directory, remote, md5
    for split, md5 in (
        ("id", "f57f7f5c1302637940f2cc858e789410"),
        ("ood_ads", "431ab0d7557a4639605ba8b67793f053"),
        ("ood_cat", "532d6cd1fe541a0ddb0aa0f99962b7db"),
        ("ood_both", "5731862978d80502bbf7017d68c2c729"),
    ):
        yield split, "valid", f"val/{split}", f"s2ef_val_{split}.tar", md5


class OC20Reader(DatasetReader):
    name = "OC20"
    fidelity = "oc20"
    keys = {"stress": None}
    formats = {
        ".extxyz": "oc20",
        ".extxyz.xz": "oc20",
        ".extxyz.gz": "oc20",
        ".extxyz.bz2": "oc20",
        ".aselmdb": "aselmdb",
    }
    archives = {
        Path(remote).name: "aselmdb"
        for _, _, _, remote, _ in oc20_files(False)
        if remote.endswith(".tar.gz")
    }

    def sources(self):
        sources = {}
        for name, split, directory, remote, digest in oc20_files(self.rattled):
            path = self.release(
                f"{directory}/{Path(remote).name}", f"{OCP}/{remote}", digest
            )
            if path.suffix == ".tar":
                path = path / path.stem / path.stem
            sources[name] = self.source(**{split: str(path)})
        return sources


def oc20_records(path, ase_records):
    """Decode the published layout directly, leaving other ExtXYZ schemas to ASE."""
    count = 0
    with open_with_compression(path, "rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            n = int(line)
            header = HEADER.fullmatch(stream.readline().strip())
            if header is None:
                yield from islice(ase_records(), count, None)
                return
            if n <= 0:
                raise ValueError(f"{path}: invalid atom count in frame {count}")
            cell, energy, free_energy, *pbc = header.groups()
            rows = [stream.readline().split() for _ in range(n)]
            species, x, y, z, move, tags, fx, fy, fz = zip(*rows, strict=True)
            yield AtomicRecord(
                numbers=np.fromiter(map(NUMBERS.__getitem__, species), np.int64, n),
                positions=np.asarray((x, y, z), dtype=np.float64).T.copy(),
                cell=np.asarray(cell.split(), dtype=np.float64).reshape(3, 3),
                pbc=np.asarray(pbc) == b"T",
                arrays={
                    "fixed": np.fromiter(map(FIXED.__getitem__, move), bool, n),
                    "tags": np.asarray(tags, dtype=np.int64),
                },
                results={
                    "energy": float(energy),
                    "free_energy": float(free_energy),
                    "forces": np.asarray((fx, fy, fz), dtype=np.float64).T.copy(),
                },
            )
            count += 1
