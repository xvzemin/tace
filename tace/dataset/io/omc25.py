################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""OMC25 molecular crystal train and validation archives."""

from .base import OCP, DatasetReader


class OMC25Reader(DatasetReader):
    name = "OMC25"
    fidelity = "omc25"

    def sources(self):
        url = f"{OCP}/omc/250802"
        return {
            "omc25": self.source(
                train=self.archive("train", f"{url}/omc_train_250802.tar.gz"),
                valid=self.archive("val", f"{url}/omc_val_250802.tar.gz"),
            )
        }
