import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import rom_am.pod as pod_module
import rom_am._parallel as parallel_module
from rom_am.pod import POD

requires_jax = pytest.mark.skipif(not parallel_module._use_jax(), reason="Requires the JAX backend")


def _controllable_blas():
    """Whether threadpoolctl can limit a BLAS here (not with Apple Accelerate, e.g. macOS pip wheels)."""
    from threadpoolctl import threadpool_info
    pod_module.sp.svd(np.eye(2))  # make sure SciPy's BLAS is loaded
    return any(p["user_api"] == "blas" for p in threadpool_info())


requires_blas_control = pytest.mark.skipif(
    not _controllable_blas(), reason="threadpoolctl cannot limit this BLAS (e.g. Apple Accelerate)")


@pytest.mark.parametrize("alg", ["svd", "snap"])
def test_pod_decomposition_and_reconstruction(alg):
    data = np.array([[3., 0., 0.], [4., 0., 0.], [0., 0., 2.], [0., 0., 0.]])
    model = POD()
    u, s, vh = model.decompose(data, alg=alg)

    assert model.kept_rank == 2
    assert u.shape == (4, 2) and vh.shape == (2, 3)
    np.testing.assert_allclose(s, [5., 2.], atol=1e-12)
    np.testing.assert_allclose(u.T @ u, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(model.reconstruct(), data, atol=1e-12)


@pytest.mark.parametrize("alg", ["svd", "snap"])
def test_pod_rank_truncation(alg):
    model = POD()
    model.decompose(np.diag([5., 2., 1.]), alg=alg, rank=2)

    assert model.kept_rank == 2
    np.testing.assert_allclose(model.singvals, [5., 2.], atol=1e-12)
    np.testing.assert_allclose(model.reconstruct(), np.diag([5., 2., 0.]), atol=1e-12)


@pytest.mark.parametrize(
    "physical,available,expected", [(6, 12, 6), (6, 2, 2), (6, 6, 6)]
)
def test_svd_physical_core_default(monkeypatch, physical, available, expected):
    monkeypatch.setattr(parallel_module, "_performance_core_count", lambda: None)
    monkeypatch.delenv("ROM_AM_SVD_THREADS", raising=False)
    monkeypatch.setattr(parallel_module.psutil, "cpu_count", lambda logical: physical)
    monkeypatch.setattr(parallel_module.os, "sched_getaffinity", lambda pid: set(range(available)),
                        raising=False)
    assert parallel_module._svd_thread_count() == expected


def test_svd_unknown_physical_cores(monkeypatch):
    monkeypatch.setattr(parallel_module, "_performance_core_count", lambda: None)
    monkeypatch.delenv("ROM_AM_SVD_THREADS", raising=False)
    monkeypatch.setattr(parallel_module.psutil, "cpu_count", lambda logical: None)
    with pytest.warns(RuntimeWarning, match="Could not detect physical CPU cores"):
        assert parallel_module._svd_thread_count() == 1


def test_performance_cores_preferred(monkeypatch):
    # E.g. Apple M1: 8 physical cores, 4 of them performance cores.
    monkeypatch.setattr(parallel_module, "_performance_core_count", lambda: 4)
    monkeypatch.setattr(parallel_module.psutil, "cpu_count", lambda logical: 8)
    monkeypatch.setattr(parallel_module.os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    monkeypatch.setattr(parallel_module.os, "cpu_count", lambda: 8)
    assert parallel_module._compute_core_count() == 4
    assert parallel_module._linux_cpu_list("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]


def test_physical_cores_without_linux_affinity(monkeypatch):
    monkeypatch.setattr(parallel_module, "_performance_core_count", lambda: None)
    monkeypatch.delattr(parallel_module.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(parallel_module.psutil, "cpu_count", lambda logical: 6)
    monkeypatch.setattr(parallel_module.os, "cpu_count", lambda: 4)
    assert parallel_module._compute_core_count() == 4


def _backends():
    """SVD backends available here: SciPy always, JAX when installed."""
    return ["scipy"] + (["jax"] if pod_module.jax is not None else [])


def _patch_svd(monkeypatch, backend, replacement):
    """Swap the SVD that POD calls for ``backend``; return the original."""
    monkeypatch.setenv("ROM_AM_SVD_BACKEND", backend)
    owner = pod_module.jnp.linalg if backend == "jax" else pod_module.sp
    original = owner.svd
    monkeypatch.setattr(owner, "svd", replacement(original))
    return original


def _blas_threads():
    from threadpoolctl import threadpool_info
    pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
    assert pools
    return {p["num_threads"] for p in pools}


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "invalid", ""])
def test_svd_invalid_thread_override(monkeypatch, backend, value):
    monkeypatch.setenv("ROM_AM_SVD_BACKEND", backend)
    monkeypatch.setenv("ROM_AM_SVD_THREADS", value)
    with pytest.raises(ValueError, match="ROM_AM_SVD_THREADS must be a positive integer"):
        POD().decompose(np.eye(3))


@requires_blas_control
@pytest.mark.parametrize("backend", _backends())
def test_svd_thread_limits_and_reconstruction(monkeypatch, backend):
    from threadpoolctl import threadpool_info

    monkeypatch.setenv("ROM_AM_SVD_THREADS", "2")
    observed = []

    def checked(svd):
        def checked_svd(*args, **kwargs):
            assert _blas_threads() == {2}
            observed.append(True)
            return svd(*args, **kwargs)
        return checked_svd

    _patch_svd(monkeypatch, backend, checked)
    before = threadpool_info()
    data = np.random.default_rng(42).standard_normal((30, 8))
    barrier = Barrier(2)

    def decompose():
        barrier.wait()
        model = POD()
        u, s, vh = model.decompose(data)
        assert all(isinstance(a, np.ndarray) for a in (u, s, vh))
        assert u.shape == (30, 8) and s.shape == (8,) and vh.shape == (8, 8)
        np.testing.assert_allclose(s, np.linalg.svd(data, compute_uv=False), rtol=1e-12)
        np.testing.assert_allclose(model.reconstruct(), data, atol=1e-12)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda _: decompose(), range(2)))
    assert len(observed) == 2
    assert threadpool_info() == before


@pytest.mark.parametrize("backend", _backends())
def test_svd_restores_limits_on_failure(monkeypatch, backend):
    from threadpoolctl import threadpool_info

    monkeypatch.setenv("ROM_AM_SVD_THREADS", "2")

    def failing(svd):
        def failing_svd(*args, **kwargs):
            raise RuntimeError("SVD failed")
        return failing_svd

    _patch_svd(monkeypatch, backend, failing)
    before = threadpool_info()
    with pytest.raises(RuntimeError, match="SVD failed"):
        POD().decompose(np.eye(3))
    assert threadpool_info() == before
    assert not getattr(parallel_module._svd_state, "inside_limit", False)


@requires_blas_control
@pytest.mark.parametrize("backend", _backends())
def test_nested_limits_reuse_outer_scope(monkeypatch, backend):
    # POD inside an outer limit scope, in the same thread or in a pool worker started with
    # ``_inherit_blas_thread_limit``, runs under the outer limit instead of deadlocking on the lock.
    monkeypatch.setenv("ROM_AM_SVD_THREADS", "2")
    seen = []

    def recording(svd):
        def recording_svd(*args, **kwargs):
            seen.append(_blas_threads())
            return svd(*args, **kwargs)
        return recording_svd

    _patch_svd(monkeypatch, backend, recording)
    data = np.random.default_rng(0).standard_normal((20, 5))
    with parallel_module._blas_thread_limit(1):
        POD().decompose(data)
        with ThreadPoolExecutor(max_workers=2,
                                initializer=parallel_module._inherit_blas_thread_limit) as pool:
            list(pool.map(lambda _: POD().decompose(data), range(4)))
    assert seen == [{1}] * 5


def test_snapshot_uses_thread_override(monkeypatch):
    monkeypatch.setenv("ROM_AM_SVD_THREADS", "invalid")
    with pytest.raises(ValueError, match="ROM_AM_SVD_THREADS must be a positive integer"):
        POD().decompose(np.eye(3), alg="snap")


def test_backend_selection(monkeypatch):
    monkeypatch.setenv("ROM_AM_SVD_BACKEND", "scipy")
    assert parallel_module._use_jax() is False
    monkeypatch.setenv("ROM_AM_SVD_BACKEND", "auto")
    assert parallel_module._use_jax() is (pod_module.jax is not None)
    monkeypatch.setenv("ROM_AM_SVD_BACKEND", "other")
    with pytest.raises(ValueError, match="ROM_AM_SVD_BACKEND"):
        parallel_module._use_jax()
    monkeypatch.setattr(parallel_module, "jax", None)
    monkeypatch.setenv("ROM_AM_SVD_BACKEND", "jax")
    with pytest.raises(ImportError):
        parallel_module._use_jax()


def test_missing_jax_uses_scipy():
    code = """
import builtins
from types import SimpleNamespace
original_import = builtins.__import__
def without_jax(name, *args, **kwargs):
    if name == "jax" or name.startswith("jax."):
        raise ModuleNotFoundError("No module named 'jax'", name="jax")
    return original_import(name, *args, **kwargs)
builtins.__import__ = without_jax
import rom_am.pod as pod
assert pod.jax is None and not pod._use_jax()
model = pod.POD()
model.decompose(pod.np.eye(3))
pod.np.testing.assert_allclose(model.reconstruct(), pod.np.eye(3))
from rom_am.tracked_param_dyn_surrogate import TrackedParamDynSurrogate
from rom_am._parallel import _batched_svd_calibrations
assert _batched_svd_calibrations is None
surrog = TrackedParamDynSurrogate.__new__(TrackedParamDynSurrogate)
surrog.reducState = SimpleNamespace(pod=SimpleNamespace(modes=pod.np.eye(3)))
surrog.reducStateLocals = [surrog.reducState]
surrog._compute_calibrations(alg="svd")
pod.np.testing.assert_allclose(surrog.stacked_calib, [pod.np.eye(3)])
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
