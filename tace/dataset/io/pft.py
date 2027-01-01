################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""MDR Phonon PBE supercells from the PFT release (Figshare 31049869)."""

from .base import DatasetReader


class PFTReader(DatasetReader):
    """Supervise equilibrium forces, stress and force constants, not total energy."""

    name = "PFT"
    fidelity = "sAlex_MPtrj"
    keys = {"energy": None, "hessian": "hessian", "direct_hessian": "hessian"}

    def sources(self):
        url = "https://ndownloader.figshare.com/files"
        train = self.release(
            "train-aselmdb.tar.gz",
            f"{url}/60964675",
            "ea4d69c068afd701d23c8d0df3f90cae",
        )
        valid = self.release(
            "val-aselmdb.tar.gz", f"{url}/60964672", "aa088fe6544c8793fc341c60e0116470"
        )
        # Held-out Phonopy YAML files are not supervised ASE records.
        self.release(
            "test.tar.gz", f"{url}/60975931", "01b3d051ada5f305b824d3bd1e960ba6"
        )
        return {"pft": self.source(train=str(train), valid=str(valid))}
