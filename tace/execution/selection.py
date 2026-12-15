################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Bounded online timing of equivalent CUDA execution paths."""

import logging
from statistics import median

import torch


class ScheduleTrial:
    """Time real calls on their current stream without running extra steps."""

    def __init__(self, samples=3):
        self.samples = samples
        self.events = [[], []]
        self.times = None

    def start(self, alternate, stream=None):
        if self.times is not None:
            return None
        events = self.events[int(alternate)]
        if len(events) > self.samples:
            return None
        begin, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        events.append((begin, end))
        begin.record(stream)
        return end

    def prefer_alternate(self):
        if self.times is None:
            if len(self.events[0]) <= self.samples:
                return False
            if len(self.events[1]) <= self.samples or not self.events[1][-1][1].query():
                return True
            # Ignore initialization and the first capture in each series.
            self.times = tuple(
                median(start.elapsed_time(end) for start, end in group[1:])
                for group in self.events
            )
            self.events = ()
            self.use_replay = self.times[1] < 0.97 * self.times[0]
            logging.debug(
                "CUDA median: direct %.3f ms, replay %.3f ms. Selected %s.",
                *self.times,
                "replay" if self.use_replay else "direct",
            )
        return self.use_replay
