"""Backend, core counting and threading for rom_am's SVDs and small decompositions.

Imports nothing from rom_am, so ``pod``, ``utils.riemannian`` and the surrogates can all import it.

- SVD backend: JAX when installed (``ROM_AM_SVD_BACKEND=auto|jax|scipy``).
- Thread count N for one SVD: ``ROM_AM_SVD_THREADS``, or the full-speed physical cores.
- ``_blas_thread_limit``: process-wide BLAS limit, serialized by a lock, reused when nested.
- Routes for many small decompositions: ``_batched_svd_calibrations`` (one JIT SVD) and
  ``_map_small_decompositions`` (plain loop, free-threaded pool or loky processes).
"""
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
from threading import Lock, local

import psutil
from joblib import Parallel, delayed, effective_n_jobs
from threadpoolctl import ThreadpoolController

try:
    import jax
    import jax.numpy as jnp
except ModuleNotFoundError as exc:
    if exc.name not in ("jax", "jaxlib"):
        raise
    jax = None
    jnp = None
else:
    jax.config.update("jax_platform_name", "cpu")
    jax.config.update("jax_enable_x64", True)

_svd_lock = Lock()
# Per-thread flag: True while the thread runs inside a ``_blas_thread_limit`` scope.
_svd_state = local()
# BLAS thread limit of the active scope; one scope at a time, guarded by ``_svd_lock``.
_active_limit = None


def _use_jax():
    """Whether SVDs run on JAX: ROM_AM_SVD_BACKEND=auto (default), jax or scipy."""
    backend = os.environ.get("ROM_AM_SVD_BACKEND", "auto").lower()
    if backend not in ("auto", "jax", "scipy"):
        raise ValueError("ROM_AM_SVD_BACKEND must be 'auto', 'jax' or 'scipy'")
    if backend == "jax" and jax is None:
        raise ImportError("ROM_AM_SVD_BACKEND='jax' requires JAX to be installed")
    return backend != "scipy" and jax is not None


@lru_cache(maxsize=1)
def _blas_threadpools():
    # Discover loaded BLAS libraries once, after NumPy and SciPy have imported.
    return ThreadpoolController()


def _sysctl_int(name):
    """Integer value of a macOS sysctl, or None if it does not exist."""
    import ctypes
    import ctypes.util
    value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    if libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
        return None
    return value.value


def _linux_cpu_list(text):
    """Parse a Linux CPU list such as ``0-7,16-23`` into CPU ids."""
    cpus = []
    for part in text.strip().split(","):
        first, _, last = part.partition("-")
        cpus.extend(range(int(first), int(last or first) + 1))
    return cpus


@lru_cache(maxsize=1)
def _performance_core_count():
    """Number of full-speed physical cores, or None where it cannot be told apart.

    Hyperthread siblings and efficiency cores slow down a multithreaded SVD: each step is
    split evenly between threads and waits for the slowest one. Counted here:
    Apple Silicon performance cores, and the physical P-cores of hybrid Intel CPUs on Linux.
    """
    try:
        if sys.platform == "darwin":
            return _sysctl_int("hw.perflevel0.physicalcpu")  # None on Intel Macs
        if sys.platform.startswith("linux"):
            with open("/sys/devices/cpu_core/cpus") as f:  # only on hybrid Intel CPUs
                cpus = _linux_cpu_list(f.read())
            cores = set()
            for cpu in cpus:
                topology = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
                with open(topology + "physical_package_id") as pkg, open(topology + "core_id") as core:
                    cores.add((pkg.read().strip(), core.read().strip()))
            return len(cores) or None
    except (OSError, ValueError):
        return None
    return None


def _compute_core_count():
    """Default SVD thread count: full-speed physical cores, capped by the CPUs available."""
    cores = _performance_core_count() or psutil.cpu_count(logical=False)
    if cores is None:
        warnings.warn("Could not detect physical CPU cores; using one worker. "
                      "Set ROM_AM_SVD_THREADS to override SVD threading.", RuntimeWarning)
        return 1
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count() or 1
    return min(cores, available)


def _svd_thread_count():
    override = os.environ.get("ROM_AM_SVD_THREADS")
    if override is not None:
        try:
            threads = int(override)
        except ValueError as exc:
            raise ValueError("ROM_AM_SVD_THREADS must be a positive integer") from exc
        if threads < 1:
            raise ValueError("ROM_AM_SVD_THREADS must be a positive integer")
        return threads

    return _compute_core_count()


@contextmanager
def _blas_thread_limit(threads=None):
    """Limit BLAS threads (default: ``_svd_thread_count()``) for the SVD, whatever its backend.

    BLAS limits are process-wide, so scopes are serialized by ``_svd_lock`` and the previous
    limits are restored on exit. A thread already inside a scope, or a worker started with
    ``_inherit_blas_thread_limit``, runs under the outer limit instead of waiting for the lock.
    """
    if getattr(_svd_state, "inside_limit", False):
        yield
        return
    global _active_limit
    if threads is None:
        threads = _svd_thread_count()
    with _svd_lock, _blas_threadpools().limit(limits=threads, user_api="blas"):
        _svd_state.inside_limit = True
        _active_limit = threads
        try:
            yield
        finally:
            _active_limit = None
            _svd_state.inside_limit = False


def _inherit_blas_thread_limit():
    """``ThreadPoolExecutor`` initializer for workers of a pool created inside ``_blas_thread_limit``."""
    _svd_state.inside_limit = True
    if _active_limit is not None:
        # OpenMP builds of BLAS keep the thread count per thread, so the creator's limit
        # does not reach the workers: set it here too. Pthreads builds share one global
        # count, which the creator's scope restores on exit.
        _blas_threadpools().limit(limits=_active_limit, user_api="blas")


if jax is not None:
    @partial(jax.jit, static_argnames="clip_singvals")
    def _batched_svd_calibrations(products, clip_singvals=False):
        """Singular values and calibrations ``u @ vh`` of a (p, r, r) stack, in one JIT SVD.

        ``clip_singvals`` drops, in each matrix, the singular directions with
        ``s <= n * eps * s_max`` (n its largest dimension), the "svd" rule of
        ``utils.linalg.clip_singular_values``, written here for jit and a whole stack.
        """
        u, s, vh = jnp.linalg.svd(products, full_matrices=False)
        if clip_singvals:
            # s is sorted in decreasing order: s[..., :1] is each matrix's s_max
            limit = max(products.shape[-2:]) * jnp.finfo(products.dtype).eps * s[..., :1]
            u = u * (s > limit)[..., None, :]
        return s, u @ vh
else:
    _batched_svd_calibrations = None


def _use_batched_svd(alg, matrices):
    """Whether small decompositions should go through ``_batched_svd_calibrations``."""
    return alg == "svd" and _use_jax() and len({m.shape for m in matrices}) == 1


def _run_with_blas_limit(func, threads, item, kwargs):
    """``func(item, **kwargs)`` under a BLAS limit of ``threads``: runs in a loky worker process."""
    with _blas_thread_limit(threads):
        return func(item, **kwargs)


def _map_small_decompositions(func, items, njobs=1, **item_kwargs):
    """``[func(item) for item in items]`` for small decompositions, on the platform's threading route.

    - Free-threaded Python: physical-core worker threads, one BLAS thread each (``njobs`` ignored).
    - ``njobs=1``: a plain loop in this process, under one BLAS limit for all items.
    - ``njobs > 1`` (or -1, as in joblib): loky worker processes, each limited to
      ``N // njobs`` BLAS threads, so that all workers together use about N threads
      (N: ``_svd_thread_count()``).

    ``item_kwargs`` are lists with one value per item, given to ``func`` by keyword:
    ``_map_small_decompositions(f, [a, b], x=[1, 2])`` is ``[f(a, x=1), f(b, x=2)]``.
    """
    for name, values in item_kwargs.items():
        if len(values) != len(items):
            raise ValueError(f"{name} has {len(values)} values for {len(items)} items")
    kwargs_list = [{name: values[i] for name, values in item_kwargs.items()} for i in range(len(items))]

    if not getattr(sys, "_is_gil_enabled", lambda: True)():
        with _blas_thread_limit(1):
            with ThreadPoolExecutor(max_workers=_compute_core_count(),
                                    initializer=_inherit_blas_thread_limit) as pool:
                return list(pool.map(lambda item, kwargs: func(item, **kwargs), items, kwargs_list))
    njobs = effective_n_jobs(njobs)

    if njobs == 1:
        with _blas_thread_limit():
            return [func(item, **kwargs) for item, kwargs in zip(items, kwargs_list)]
    threads = max(1, _svd_thread_count() // njobs)

    return Parallel(n_jobs=njobs, backend='loky')(
        delayed(_run_with_blas_limit)(func, threads, item, kwargs)
        for item, kwargs in zip(items, kwargs_list))
