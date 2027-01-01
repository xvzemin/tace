################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""OPoly26 polymer splits within one shared archive."""

from .base import OCP, DatasetReader


class OPoly26Reader(DatasetReader):
    name = "OPoly26"
    fidelity = "omol25_opoly26"
    keys = {"total_charge": "charge", "total_spin": "spin", "stress": None}

    def sources(self):
        filename = "op26_train_val_260302.tar.gz"
        path = self.release(f"train_val/{filename}", f"{OCP}/op26/{filename}")
        return {
            "opoly26": self.source(train=str(path / "train"), valid=str(path / "val"))
        }
