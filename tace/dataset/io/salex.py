################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from .base import OCP, DatasetReader


class SAlexReader(DatasetReader):
    name = "sAlex"
    fidelity = "sAlex_MPtrj"

    def sources(self):
        url = f"{OCP}/omat/241018/sAlex"
        return {
            "sAlex": self.source(
                train=self.archive("train", f"{url}/train.tar.gz"),
                valid=self.archive("val", f"{url}/val.tar.gz"),
            )
        }
