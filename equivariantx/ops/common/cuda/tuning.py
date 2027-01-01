"""Device-local timings for numerically checked CUDA schedules."""

import hashlib
import json
import math
import tempfile
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import torch

SCHEDULES = OrderedDict()


@lru_cache(maxsize=64)
def source_key(filename):
    try:
        return hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    except OSError:
        return str(filename)


def timing_path(device, signature, *, directory=None):
    from .runtime import CACHE_DIR

    props = torch.cuda.get_device_properties(device)
    key = (
        props.name,
        props.major,
        props.minor,
        props.multi_processor_count,
        torch.__version__,
        torch.version.cuda,
        torch.backends.cuda.matmul.allow_tf32,
        source_key(__file__),
        signature,
    )
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    return (directory or CACHE_DIR) / "timings" / f"{digest}.json"


def read_timings(path, choices):
    """Require the reference schedule; incorrect alternatives may have been excluded."""
    choices = tuple(choices)
    try:
        values = json.loads(path.read_text(encoding="utf8"))
        if (
            isinstance(values, dict)
            and choices
            and choices[0] in values
            and values.keys() <= set(choices)
            and all(
                type(v) in (int, float) and 0 < v < math.inf for v in values.values()
            )
        ):
            return values
    except (OSError, ValueError, OverflowError):
        pass
    return None


def write_timings(path, values):
    if not values or not all(0 < v < math.inf for v in values.values()):
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        file = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        temp = Path(file.name)
        try:
            with file:
                file.write(json.dumps(values).encode())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    except OSError:
        pass


def outputs_match(actual, reference):
    for value, expected in zip(actual, reference, strict=True):
        tolerance = 5e-9 if value.dtype == torch.float64 else 5e-4
        if not torch.allclose(value, expected, atol=tolerance, rtol=tolerance):
            return False
    return True


def select_schedule(
    key, device, choices, run, check, *, directory=None, matches=torch.equal
):
    """Time isolated workspaces, excluding preparation and numerically different outputs."""
    cache_key = device, torch.backends.cuda.matmul.allow_tf32, key, choices
    if cache_key in SCHEDULES:
        return SCHEDULES[cache_key]
    if torch.cuda.is_current_stream_capturing():
        return choices[0]
    path = timing_path(device, (key, choices), directory=directory)
    labels = {str(c): c for c in choices}
    times = read_timings(path, labels)
    if times is None:
        with torch.cuda.device(device), torch.no_grad():
            times = {}
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            reference = None
            for label, choice in labels.items():
                run(choice)
                actual = check()
                if reference is None:
                    reference = actual
                elif not matches(actual, reference):
                    continue
                start.record()
                for _ in range(5):
                    run(choice)
                stop.record()
                stop.synchronize()
                times[label] = start.elapsed_time(stop) / 5
        write_timings(path, times)
    selected = labels[min(times, key=times.get)]
    baseline = str(choices[0])
    if min(times.values()) >= 0.97 * times[baseline]:
        selected = choices[0]
    if len(SCHEDULES) >= 512:
        SCHEDULES.popitem(last=False)
    SCHEDULES[cache_key] = selected
    return selected
