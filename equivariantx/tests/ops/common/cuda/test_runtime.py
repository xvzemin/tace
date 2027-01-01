"""Test the CUDA runtime build lock, compiler and kernel cache."""

import logging
import os
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, Mock

import psutil
import pytest

import equivariantx.ops.common.cuda.runtime as cuda
from equivariantx.ops.common.cuda.tuning import read_timings, write_timings


def test_schedule_cache_validates_choices_and_times(tmp_path):
    path = tmp_path / "cache" / "kernel.json"
    choices = ("direct", "replay")
    assert read_timings(path, choices) is None
    write_timings(path, {"direct": 1.5, "replay": 1.0})
    assert read_timings(path, choices) == {"direct": 1.5, "replay": 1.0}
    assert read_timings(path, ("direct",)) is None
    write_timings(path, {"direct": 1.5})
    assert read_timings(path, choices) == {"direct": 1.5}
    for invalid in (
        '{"replay": 1.0}',
        "{",
        '{"direct": 0}',
        '{"direct": true}',
        '{"direct": NaN}',
    ):
        path.write_text(invalid)
        assert read_timings(path, choices) is None


@pytest.fixture
def extension(tmp_path, monkeypatch):
    import torch.utils.cpp_extension as extension

    (tmp_path / "bin").mkdir()
    monkeypatch.setattr(extension, "CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    logger = logging.getLogger("filelock")
    monkeypatch.setattr(logger, "filters", list(logger.filters))
    return extension


def runtime_directory(namespace, cuda_home):
    source = (Path(cuda.__file__).parent / "csrc" / "runtime.cpp").read_bytes()
    return namespace["_runtime_directory"](source, cuda_home)


@pytest.mark.parametrize(
    "platform,lib_dir", [("linux", "lib64"), ("linux", "lib"), ("win32", "lib/x64")]
)
def test_runtime_linker_flags(monkeypatch, tmp_path, extension, platform, lib_dir):
    namespace = runpy.run_path(cuda.__file__)
    monkeypatch.setattr(sys, "platform", platform)
    build_dir = runtime_directory(namespace, tmp_path)
    build_dir.mkdir(parents=True)
    (build_dir.parent / "lock").touch()
    (build_dir / "lock").touch()
    lib_dir = tmp_path / lib_dir
    lib_dir.mkdir(parents=True)
    load = Mock(return_value=object())
    dll_directory = MagicMock()
    monkeypatch.setattr(os, "add_dll_directory", dll_directory, raising=False)
    monkeypatch.setattr(extension, "load", load)
    try:
        assert namespace["runtime"]() is load.return_value
        kwargs = load.call_args.kwargs
        assert kwargs["build_directory"] == str(build_dir)
        assert not (build_dir / "lock").exists()
        assert (build_dir.parent / "lock").exists()
        if platform == "win32":
            dll_directory.assert_called_once_with(str(tmp_path / "bin"))
            assert kwargs["extra_cflags"] == ["/O2"]
            assert kwargs["extra_ldflags"] == [
                f"/LIBPATH:{tmp_path / 'lib' / 'x64'}",
                "nvrtc.lib",
                "cuda.lib",
            ]
        else:
            dll_directory.assert_not_called()
            assert kwargs["extra_cflags"] == ["-O3"]
            assert "-lnvrtc" in kwargs["extra_ldflags"]
            assert "-lcuda" in kwargs["extra_ldflags"]
            assert f"-L{lib_dir}" in kwargs["extra_ldflags"]
            assert f"-Wl,-rpath,{lib_dir}" in kwargs["extra_ldflags"]
    finally:
        namespace["_POOL"].shutdown()


def test_runtime_build_lock(monkeypatch, tmp_path, extension):
    from filelock import FileLock

    namespace = runpy.run_path(cuda.__file__)
    build_dir = runtime_directory(namespace, tmp_path)
    build_dir.mkdir(parents=True)
    started, loaded = Event(), Event()

    def build_lock(*args, **kwargs):
        started.set()
        return FileLock(*args, **kwargs)

    def load(**kwargs):
        assert not (build_dir / "lock").exists()
        loaded.set()

    monkeypatch.setattr("filelock.FileLock", build_lock)
    monkeypatch.setattr(extension, "load", load)
    script = """
import sys
from pathlib import Path
from filelock import FileLock
with FileLock(sys.argv[1] + ".lock"):
    Path(sys.argv[1], "lock").touch()
    print("locked", flush=True)
    sys.stdin.read()
"""
    try:
        with subprocess.Popen(
            [sys.executable, "-c", script, str(build_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as owner:
            assert owner.stdout.readline().strip() == "locked"
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(namespace["runtime"])
                try:
                    assert started.wait(10)
                    assert not loaded.wait(0.1)
                    assert (build_dir / "lock").exists()
                finally:
                    owner.kill()
                    owner.wait(timeout=10)
                pending.result(timeout=10)
            assert loaded.is_set()
    finally:
        namespace["_POOL"].shutdown()


def test_runtime_cache_across_checkouts(monkeypatch, tmp_path, extension):
    monkeypatch.setattr(extension, "load", lambda **kw: Path(kw["sources"][0]))

    def load(checkout, source):
        (checkout / "csrc").mkdir(parents=True, exist_ok=True)
        (checkout / "csrc" / "runtime.cpp").write_bytes(source)
        shutil.copyfile(cuda.__file__, checkout / "runtime.py")
        ns = runpy.run_path(str(checkout / "runtime.py"))
        try:
            return ns["runtime"]()
        finally:
            ns["_POOL"].shutdown()

    a, b = tmp_path / "a", tmp_path / "b"
    first = load(a, b"source")
    assert first.parent.parent == tmp_path / ".cache" / "eqx" / "cuda" / "runtime"
    os.utime(first, (1000000000, 1000000000))
    stamp = first.stat().st_mtime_ns
    assert load(b, b"source") == first
    assert first.stat().st_mtime_ns == stamp
    other = load(b, b"changed")
    assert other.parent != first.parent
    assert other.read_bytes() == b"changed"
    assert load(a, b"source") == first
    assert first.stat().st_mtime_ns == stamp
    first.write_bytes(b"incomplete")
    assert load(b, b"source").read_bytes() == b"source"


@pytest.mark.parametrize("cores,threads", [(192, 384), (None, 64), (None, None)])
def test_compilation_workers(monkeypatch, cores, threads):
    monkeypatch.setattr(
        psutil, "cpu_count", lambda logical=True: threads if logical else cores
    )
    monkeypatch.setattr(psutil, "Process", object)
    logger = logging.getLogger("filelock")
    monkeypatch.setattr(logger, "filters", list(logger.filters))
    namespace = runpy.run_path(cuda.__file__)
    pool = namespace["_POOL"]
    try:
        assert pool._max_workers == (cores or threads or 1)
        assert not pool._threads
    finally:
        pool.shutdown()


def test_physical_cores_with_affinity(monkeypatch):
    monkeypatch.setattr(
        psutil, "cpu_count", lambda logical=True: 384 if logical else 192
    )
    monkeypatch.setattr(
        psutil.Process, "cpu_affinity", lambda self: [0, 192, 1], raising=False
    )
    monkeypatch.setattr(sys, "platform", "win32")
    assert cuda.physical_cpu_count() == 3
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        Path, "read_bytes", lambda path: b"1,193" if "cpu1" in path.parts else b"0,192"
    )
    assert cuda.physical_cpu_count() == 2


def test_cuda_cache_does_not_log_lock_creation(
    tmp_path, monkeypatch, caplog, extension
):
    from types import SimpleNamespace

    from filelock import FileLock

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(extension, "load", lambda **kw: object())
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.DEBUG, logger="filelock")
    namespace = runpy.run_path(cuda.__file__)
    try:
        assert namespace["runtime"]() is namespace["runtime"]()
        build_dir = runtime_directory(namespace, tmp_path)
        with FileLock(str(build_dir / "lock")):
            pass
        assert caplog.text.count("EQX CUDA cache:") == 1
        assert str(tmp_path / ".cache" / "eqx" / "cuda") in caplog.text
        monkeypatch.setenv("RANK", "1")
        namespace["_log_cache_directory"].cache_clear()
        namespace["_log_cache_directory"]()
        assert caplog.text.count("EQX CUDA cache:") == 1
    finally:
        namespace["_POOL"].shutdown()
    calls = []
    compiler = SimpleNamespace(
        version=lambda: (1, 0),
        compile=lambda source, options: calls.append(source) or b"test binary",
    )
    for _ in range(2):
        assert (
            namespace["compile_binary"]("test source", (), compiler) == b"test binary"
        )
    assert calls == ["test source"]
    assert not [record for record in caplog.records if record.name == "filelock"]
    logger = logging.getLogger("filelock")
    logger.debug("Other lock: %s", str(tmp_path / "other.lock"))
    logger.warning("Cache warning: %s", str(tmp_path / "eqx/cuda/test.lock"))
    assert len([record for record in caplog.records if record.name == "filelock"]) == 2
