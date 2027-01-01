################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""OMol25 training and validation releases with graph-level electronic states."""

from .base import OCP, DatasetReader


class OMol25Reader(DatasetReader):
    name = "OMol25"
    fidelity = "omol25_opoly26"
    keys = {"total_charge": "charge", "total_spin": "spin", "stress": None}

    def sources(self):
        url = f"{OCP}/omol/250514"
        return {
            "omol25": self.source(
                train=self.archive("train/omol-1", f"{url}/train.tar.gz"),
                valid=self.archive("val/omol-0", f"{url}/val.tar.gz"),
            )
        }
