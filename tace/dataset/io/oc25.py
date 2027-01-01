################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""OC25 energy and force labels for catalyst structures."""

from .base import OCP, DatasetReader


class OC25Reader(DatasetReader):
    name = "OC25"
    fidelity = "oc25"
    keys = {"stress": None}

    def sources(self):
        url = f"{OCP}/oc25/250825"
        return {
            "oc25": self.source(
                train=self.archive("train", f"{url}/oc25_train.tar.gz"),
                valid=self.archive("val", f"{url}/oc25_val.tar.gz"),
            )
        }
