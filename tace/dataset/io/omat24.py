################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""OMat24 AIMD and rattled ensembles, sampled as separate sources."""

from .base import OCP, DatasetReader


def omat_files():
    """Map the concise local names to the original OMat24 release names."""
    for ensemble in ("npt", "nvt"):
        for t in (1000, 3000):
            yield "omat_aimd", f"{ensemble}-{t}", f"aimd-from-PBE-{t}-{ensemble}"
    for t in (300, 500, 1000):
        yield "omat_rattle", f"rattle-{t}", f"rattled-{t}"
        yield "omat_rattle", f"sub-rattle-{t}", f"rattled-{t}-subsampled"
    yield "omat_rattle", "rattle-relax", "rattled-relax"


class OMat24Reader(DatasetReader):
    name = "OMAT24"
    fidelity = "omat24"

    def sources(self):
        sources = {
            name: self.source(train=[], valid=[])
            for name in ("omat_aimd", "omat_rattle")
        }
        for name, local, remote in omat_files():
            for stage, split, date, stem in (
                ("train", "train", "241018", local),
                ("valid", "val", "241220", remote),
            ):
                path = self.release(
                    f"{split}/{stem}.tar.gz",
                    f"{OCP}/omat/{date}/omat/{split}/{remote}.tar.gz",
                )
                sources[name][stage].append(str(path))
        return sources
