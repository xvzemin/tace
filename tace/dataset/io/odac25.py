################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""ODAC25 filtered train and validation releases."""

from .base import PUBLIC, DatasetReader


class ODAC25Reader(DatasetReader):
    name = "ODAC25"
    fidelity = "odac25"
    keys = {"stress": None}

    def sources(self):
        prefix = "dac/odac25/20250918/odac25_filtered"
        return {
            "odac25": self.source(
                train=self.archive(
                    "train", f"{PUBLIC}/large_objects/{prefix}_train.tar.gz"
                ),
                valid=self.archive("val", f"{PUBLIC}/{prefix}_val.tar.gz"),
            )
        }
