import numpy as np
import scipy.linalg as sp
import os
import sys
import warnings
from threading import Lock
from functools import lru_cache

import psutil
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


def _physical_core_count():
    physical_cores = psutil.cpu_count(logical=False)
    if physical_cores is None:
        warnings.warn("Could not detect physical CPU cores; using one worker. "
                      "Set ROM_AM_SVD_THREADS to override SVD threading.", RuntimeWarning)
        return 1
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count() or 1
    return min(physical_cores, available)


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

    return _physical_core_count()


class POD:
    """
    Proper Orthogonal Decomposition Class

    """

    def __init__(self):
        self.kept_rank = None
        self.singvals = None
        self.modes = None
        self.time = None
        self._pod_coeff = None
        self.invertedModes = []
        self.invertedModesAccumulated = []

    def decompose(self, X, alg="svd", rank=None, opt_trunc=False, tikhonov=0, thin=False):
        """Computes the proper orthogonal decomposition, training the model on the input data X.

        Parameters
        ----------
        X : numpy.ndarray
            Snapshot matrix data, of (N, m) size
        alg : str, optional
            Whether to use the SVD on decomposition ("svd") or
            the eigenvalue problem on snaphot matrices ("snap")
            Default : "svd"
        rank : None, int or float, optional
            if rank = 0 or rank is None All the ranks are kept,
            unless their singular values are zero
            if 0 < rank < 1, it is used as the percentage of
            the energy that should be kept, and the rank is
            computed accordingly
            Default : None
        opt_trunc : bool, optional
            if True an optimal truncation/threshold is estimated,
            based on the algorithm of Gavish and Donoho [1]
            Default : False
        tikhonov : int or float, optional
            tikhonov parameter for regularization
            If 0, no regularization is applied, if float, it is used as
            the lambda tikhonov parameter
            Default : 0

        References
        ----------

        [1] On dynamic mode decomposition:  Theory and applications,
        Journal of Computational Dynamics,1,2,391,421,2014-12-1,
        Jonathan H. Tu,Clarence W. Rowley,Dirk M. Luchtenburg,
        Steven L. Brunton,J. Nathan Kutz,2158-2491_2014_2_391,


        """
        min_dim = min(X.shape[0], X.shape[1])
        if rank is None:
            rank = min_dim
        else:
            if rank < 0 or (rank > 1 and not isinstance(rank, int) and
                            not isinstance(rank, np.int64) and
                            not isinstance(rank, np.int32)):
                raise ValueError("Invalid rank value, it should be an integer greater "
                                 "than 0 or a float between 0 and 1")
            if rank > min_dim:
                warnings.warn("The rank chosen for reconstruction should not be greater than "
                              "the smallest data dimension m, the rank is now chosen as m")
                rank = min_dim

        if alg == "svd":
            if _use_jax():
                # BLAS limits are process-wide; avoid overlapping POD limit scopes.
                with _svd_lock, _blas_threadpools().limit(limits=_svd_thread_count(), user_api="blas"):
                    u, s, vh = jnp.linalg.svd(X, False)
                    # Materialize asynchronous JAX results before restoring the limits.
                    u = np.array(u)
                    s = np.array(s)
                    vh = np.array(vh)
            else:
                u, s, vh = sp.svd(X, False)

            if opt_trunc:
                if X.shape[0] <= X.shape[1]:
                    beta = X.shape[0]/X.shape[1]
                else:
                    beta = X.shape[1]/X.shape[0]
                omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
                tau = np.median(s) * omega
                rank = np.sum(s > tau)
            else:
                if rank == 0 or rank == min_dim:
                    if thin:
                        rank = min_dim
                    else:
                        rank = len(s[s > 1e-10])
                elif 0 < rank < 1:
                    rank = np.searchsorted(
                        np.cumsum(s**2 / (s**2).sum()), rank) + 1

            u = u[:, :rank]
            vh = vh[:rank, :]
            s = s[:rank]

        elif alg == "snap":
            cov = X.T @ X
            lambd, v = np.linalg.eigh(cov)

            lambd = np.flip(lambd)
            v = np.flip(v, 1)
            lambd[lambd < 1e-10] = 0
            s = np.sqrt(lambd)

            if opt_trunc:
                if X.shape[0] <= X.shape[1]:
                    beta = X.shape[0]/X.shape[1]
                else:
                    beta = X.shape[1]/X.shape[0]
                omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
                tau = np.median(s) * omega
                rank = np.sum(s > tau)
            else:
                if rank == 0 or rank == min_dim:
                    if thin:
                        rank = min_dim
                    else:
                        rank = len(lambd[lambd > 1e-10])
                elif 0 < rank < 1:
                    rank = np.searchsorted(
                        np.cumsum(s**2 / (s**2).sum()), rank) + 1

            s = s[:rank]
            s_inv = np.zeros(s.shape)
            s_inv[s > 1e-10] = 1.0 / s[s > 1e-10]
            v = v[:, :rank]
            vh = v.T

            u = X @ v[:, :rank] * s_inv
        else:
            raise AssertionError

        self.kept_rank = rank

        self.singvals = s
        self.modes = u
        self.time = vh

        self.tikhonov = tikhonov

        return u, s, vh

    def reconstruct(self, rank=None):
        """Reconstruct the data input using the POD Model.

        Parameters
        ----------
        rank: int or None
            ranks kept for prediction: it should be a hard threshold integer
            and greater than the rank chose/computed in the decomposition
            phase. If None, the same rank already computed is used
            Default : None

        Returns
        ----------
            numpy.ndarray, size (N, m)
            POD Reconstruction on the time steps where the input snapshots are taken
        """
        if self.singvals is None:
            raise Exception("The POD decomposition hasn't been executed yet")

        if rank is None:
            rank = self.kept_rank
        elif not (isinstance(rank, int) and 0 < rank < self.kept_rank):
            warnings.warn("The rank chosen for reconstruction should be an integer smaller than the "
                          "rank chosen/computed at the decomposition phase. Please see the rank value by self.kept_rank")
            rank = self.kept_rank

        return (self.modes[:, :rank] * self.singvals[:rank]) @ self.time[:rank, :]

    def project(self, new_data):
        """Project new high-dimensional data on the POD subspace

        Parameters
        ----------
        new_data: numpy.ndarray
            New matrix data, of (N, m) size

        Returns
        ----------
            numpy.ndarray, size (r, m)
            POD projection on the r-dimensional (r=kept_rank) POD subspace
        """
        return self.modes.T @ new_data

    def inverse_project(self, new_reduced_data):
        """Project new high-dimensional data on the POD subspace

        Parameters
        ----------
        new_data: numpy.ndarray
            New matrix data, of (r, m) size

        Returns
        ----------
            numpy.ndarray, size (r, m)
            POD projection on the r-dimensional (r=kept_rank) POD subspace
        """
        return self.modes @ new_reduced_data

    def invertOrientation(self, modeId):

        self.modes[:, modeId] *= -1
        self.time[modeId, :] *= -1
        if self._pod_coeff is not None:
            self._pod_coeff[modeId, :] *= -1
        self.invertedModes.append(modeId)
        self.invertedModes = list(set(self.invertedModes))

    def fillInvertedModesAccumulated(self):
        self.invertedModesAccumulated = list(
            set(self.invertedModesAccumulated).symmetric_difference(set(self.invertedModes)))

    @property
    def pod_coeff(self):

        if self._pod_coeff is None:
            self._pod_coeff = (self.time.T * self.singvals).T
        return self._pod_coeff

    @property
    def modes_inverted(self):
        modes = self.modes.copy()
        modes[:, self.invertedModes] *= -1
        return modes

    @property
    def modes_inverted_accumulated(self):
        modes = self.modes.copy()
        modes[:, self.invertedModesAccumulated] *= -1
        return modes

    def project_inverted(self, new_data):
        return self.modes_inverted.T @ new_data

    def project_inverted_accumulated(self, new_data):
        return self.modes_inverted_accumulated.T @ new_data

    def inverse_project_inverted(self, new_data):
        return self.modes_inverted @ new_data

    def inverse_project_inverted_accumulated(self, new_data):
        return self.modes_inverted_accumulated @ new_data

    def _truncate(self, new_dim):
        self.modes = self.modes[:, :new_dim]
        self._pod_coeff = self._pod_coeff[:new_dim, :]
        self.time = self.time[:new_dim, :]
        self.singvals = self.singvals[:new_dim]
