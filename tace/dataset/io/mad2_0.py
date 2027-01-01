################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""MAD-2.0 r²SCAN data from Materials Cloud, record v2cas-xh553."""

from itertools import islice

import numpy as np
from ase.data import atomic_numbers
from ase.io.extxyz import key_val_str_to_dict
from ase.io.formats import open_with_compression

from .base import DatasetReader, Release
from .records import AtomicRecord

URL = "https://archive.materialscloud.org/records/v2cas-xh553/files"
# Keep the PBE labels, external benchmark and rejected structures out of dataset/.
FILES = {
    "control.in": "47ba7c09730ca3e075f4c0869a84027f",
    "pbe/mad-2.0-pbe-test.xyz.gz": "59d8e820f05bbf3a9dadc84f3f57199b",
    "pbe/mad-2.0-pbe-train.xyz.gz": "4f924149abc05db7d4b4dd6fddb03081",
    "pbe/mad-2.0-pbe-val.xyz.gz": "4c0becde29180d7d6e87fd4023c2240a",
    "rejected/mad-2.0-r2scan-llpr-rejected.xyz.gz": "b866cb757b5c79b67e7a7cbe0fa2af3c",
    "madbench/mad-2.0-r2scan-madbench.xyz.gz": "f9e45dbd2f2330eddd8e2a6766b22a48",
    "dataset/mad-2.0-r2scan-test.xyz.gz": "377b66906f62ec340adf8d9d16e6aedb",
    "dataset/mad-2.0-r2scan-train.xyz.gz": "e7d3b4b9792298bafca1b891097cf17b",
    "dataset/mad-2.0-r2scan-val.xyz.gz": "1d4b2a6e027b5898a3a6030082559b87",
    "options.yaml": "493f1f1dc722b99a20d7a21340c60d1e",
    "r2scan-free-atom-energies.json": "c5024c42ba7cccad02f8f235023ffc79",
    "README.md": "4f1417a4dd73c0a652c1d26fa10143f1",
}


class MAD2_0Reader(DatasetReader):
    """Use raw all-electron energies with the matching r²SCAN monomers."""

    name = "MAD2.0"
    fidelity = "mad2_0"
    formats = {".xyz.gz": "mad2.0", ".xyz": "mad2.0"}
    keys = {"energy": "total_energy"}

    def sources(self):
        for relative, checksum in FILES.items():
            path = self.base.parent / relative
            self.files.append(Release(path, f"{URL}/{path.name}?download=1", checksum))
        return {
            "mad2_0": self.source(
                train=str(self.base / "mad-2.0-r2scan-train.xyz.gz"),
                valid=str(self.base / "mad-2.0-r2scan-val.xyz.gz"),
            )
        }


def mad_records(path, ase_records):
    """Stream official frames without staging the entire uncompressed XYZ."""
    with open_with_compression(path, "rt") as stream:
        count = 0
        for line in stream:
            if not line.strip():
                continue
            n = int(line)
            info = key_val_str_to_dict(stream.readline())
            if info.pop("Properties", None) != "species:S:1:pos:R:3:forces:R:3":
                yield from islice(ase_records(), count, None)
                return
            if n <= 0:
                raise ValueError(f"{path}: invalid atom count in frame {count}")
            rows = [stream.readline().split() for _ in range(n)]
            species, x, y, z, fx, fy, fz = zip(*rows, strict=True)
            results = {"forces": np.asarray((fx, fy, fz), dtype=np.float64).T.copy()}
            if "stress" in info:
                results["stress"] = info.pop("stress")
            cell = info.pop("Lattice", None)
            pbc = info.pop("pbc", [cell is not None] * 3)
            yield AtomicRecord(
                numbers=np.fromiter(
                    map(atomic_numbers.__getitem__, species), np.int64, n
                ),
                positions=np.asarray((x, y, z), dtype=np.float64).T.copy(),
                cell=cell.T if cell is not None else np.zeros((3, 3)),
                pbc=np.asarray(pbc, dtype=bool),
                info=info,
                results=results,
            )
            count += 1
