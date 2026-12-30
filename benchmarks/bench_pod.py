"""Timing benchmarks for the SVD-heavy parts of ROM_AM, run with airspeed velocity (asv).

asv runs this suite against older commits too, so only use APIs that already
exist on ``main`` (``POD.decompose`` and ``TrackedParamDynSurrogate._compute_calibrations``).

    asv run main^..HEAD          # time every commit of the current branch
    asv continuous main HEAD     # compare two commits, flag regressions
"""

import numpy as np

from rom_am.pod import POD


def _snapshots(n_rows, n_cols, rank=None, seed=0):
    """Snapshot-like matrix: fast-decaying spectrum plus a little noise."""
    rng = np.random.default_rng(seed)
    if rank is None:
        rank = min(n_rows, n_cols)
    left = np.linalg.qr(rng.standard_normal((n_rows, rank)))[0]
    right = np.linalg.qr(rng.standard_normal((n_cols, rank)))[0]
    singvals = np.exp(-np.arange(rank) / (rank / 8))
    noise = 1e-6 * rng.standard_normal((n_rows, n_cols))
    return (left * singvals) @ right.T + noise


class TimePODDecompose:
    """``POD.decompose`` on tall snapshot matrices (n_dofs x n_snapshots)."""

    params = (
        [(10_000, 100), (50_000, 500), (5_000, 1_000)],
        ["svd", "snap"],
    )
    param_names = ["shape", "alg"]
    timeout = 300

    def setup(self, shape, alg):
        self.X = _snapshots(*shape)
        # Warm-up call: excludes JAX compilation and BLAS thread start-up from the timings.
        POD().decompose(self.X, alg=alg)

    def time_decompose(self, shape, alg):
        POD().decompose(self.X, alg=alg)


class TimePODDecomposeTruncated:
    """``POD.decompose`` with energy-based and optimal (Gavish-Donoho) truncation."""

    params = ([0.999, "opt_trunc"],)
    param_names = ["truncation"]

    def setup(self, truncation):
        self.X = _snapshots(20_000, 400)
        self.kwargs = {"opt_trunc": True} if truncation == "opt_trunc" else {"rank": truncation}
        POD().decompose(self.X, alg="svd", **self.kwargs)

    def time_decompose(self, truncation):
        POD().decompose(self.X, alg="svd", **self.kwargs)


class TimeTrackedCalibrations:
    """``TrackedParamDynSurrogate._compute_calibrations``: one small SVD per local basis."""

    params = ([20, 100], [10, 50])
    param_names = ["rank", "n_locals"]
    timeout = 300

    def setup(self, rank, n_locals):
        from types import SimpleNamespace
        try:
            from rom_am.tracked_param_dyn_surrogate import TrackedParamDynSurrogate as Surrogate
            state_reducer, local_reducers = "reducState", "reducStateLocals"
        except ImportError:  # commits before the rename
            from rom_am.tracked_fluid_surrogate import TrackedFluidSurrog as Surrogate
            state_reducer, local_reducers = "reducLoad", "reducLoadLocals"

        n_dofs = 5_000
        rng = np.random.default_rng(0)

        def basis():
            return SimpleNamespace(pod=SimpleNamespace(
                modes=np.linalg.qr(rng.standard_normal((n_dofs, rank)))[0]))

        # Bypass training: the calibration only needs the global and local bases.
        self.surrog = Surrogate.__new__(Surrogate)
        setattr(self.surrog, state_reducer, basis())
        setattr(self.surrog, local_reducers, [basis() for _ in range(n_locals)])
        self.surrog._compute_calibrations(njobs=1, alg=None)

    def time_compute_calibrations(self, rank, n_locals):
        self.surrog._compute_calibrations(njobs=1, alg=None)


class TimeMinDistBase:
    """``utils.riemannian.minDistBase`` with calibrations: the path real runs take in ``initialize_predictions``."""

    params = ([20, 100], [10, 50], [None, "svd"])
    param_names = ["rank", "n_locals", "alg"]
    timeout = 300

    def setup(self, rank, n_locals, alg):
        rng = np.random.default_rng(0)
        n_dofs = 5_000
        self.measure = np.linalg.qr(rng.standard_normal((n_dofs, rank)))[0]
        self.bases = [np.linalg.qr(self.measure + 0.3 * rng.standard_normal((n_dofs, rank)))[0]
                      for _ in range(n_locals)]
        self.time_min_dist_base(rank, n_locals, alg)

    def time_min_dist_base(self, rank, n_locals, alg):
        try:
            from rom_am.utils.riemannian import minDistBase
        except ImportError:  # commits before the split of rom_am/utils.py
            from rom_am.utils import minDistBase
        minDistBase(self.bases, self.measure, alg=alg, compute_calibration=True)
