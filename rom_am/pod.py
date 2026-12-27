import numpy as np
import scipy.linalg as sp
import warnings

from rom_am._parallel import jax, jnp, _use_jax, _blas_thread_limit  # noqa: F401  (jax, jnp: used by callers)

def clip_singular_values(matrix_shape, singular_values, alg):
    """Tolerance below which singular values are numerical noise.

    The singular values (or the directions they carry) below the returned value
    are not resolved in double precision and should be discarded. The tolerance
    is relative to the largest singular value, so the decision does not depend
    on the scale of the data. The function only returns the threshold; the
    caller does the clipping.

    Parameters
    ----------
    matrix_shape : tuple of int
        Shape of the decomposed matrix X (for "snap", the shape of X, not of
        the X.T @ X matrix): its largest dimension n enters the tolerance.
    singular_values : numpy.ndarray, of size (r, )
        Singular values of X. For "snap", the square roots of the eigenvalues
        of X.T @ X. An empty array gives a tolerance of 0.
    alg : str
        Algorithm that computed the singular values: "svd" or "snap".

    Returns
    -------
    float
        The tolerance, with eps the float64 machine epsilon (about 2.2e-16):
            - "svd":  n * eps * s_max
            - "snap": sqrt(n * eps) * s_max

    Raises
    ------
    ValueError
        If alg is neither "svd" nor "snap".

    Notes
    -----
    A backward-stable SVD computes the singular values of X with an absolute
    error of about n * eps * s_max, so smaller values cannot be told apart from
    zero. This is the rule of ``numpy.linalg.matrix_rank``.

    "snap" computes the eigenvalues s**2 of X.T @ X instead, with an absolute
    error of about n * eps * s_max**2. A singular value is therefore only
    reliable above sqrt(n * eps) * s_max: forming X.T @ X squares the
    condition number. For n = 120, the tolerances are about 2.7e-14 * s_max
    ("svd") and 1.6e-7 * s_max ("snap").

    References
    ----------
    [1] G. H. Golub and C. F. Van Loan, Matrix Computations, 4th ed.,
    Johns Hopkins University Press, 2013, Sections 2.4 and 8.6.
    """
    max_sing_val = 0
    if len(singular_values) > 0:
        max_sing_val = np.max(singular_values)
    if  alg=="svd":
        return max(matrix_shape) * np.finfo(float).eps * max_sing_val
    elif alg == "snap":
        return np.sqrt(max(matrix_shape) * np.finfo(float).eps)*max_sing_val
    else:
        raise ValueError("Invalid method, choose `snap` or `svd`.")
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
            with _blas_thread_limit():
                if _use_jax():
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
                        limit = clip_singular_values(X.shape, s, alg)
                        rank = len(s[s > limit])
                elif 0 < rank < 1:
                    rank = np.searchsorted(
                        np.cumsum(s**2 / (s**2).sum()), rank) + 1

            u = u[:, :rank]
            vh = vh[:rank, :]
            s = s[:rank]

        elif alg == "snap":
            cov = X.T @ X
            # For POD, rank = min_dim means all the ranks, like rank = 0
            v, s, s_inv, rank = covariance_eigendecomposition(cov,
                                                              rank=0 if rank == min_dim else rank,
                                                              opt_trunc=opt_trunc,
                                                              snap_matrix_shape=X.shape,
                                                              thin=thin)
            vh = v.T
            u = X @ v * s_inv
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

def covariance_eigendecomposition(covariance_matrix, rank, opt_trunc, snap_matrix_shape, thin):
    """Singular values and right singular vectors of X from its Gram matrix X.T @ X.

    The "snap" algorithm, shared by ``POD.decompose(alg="snap")`` and the kernel
    DMDs, where the Gram matrix is a kernel matrix k(X, X). The eigenvalues
    lambda of the Gram matrix give the singular values s = sqrt(lambda); the
    directions below the "snap" tolerance of ``clip_singular_values`` are set
    to s = 0 and get s_inv = 0.

    Parameters
    ----------
    covariance_matrix : numpy.ndarray, of size (m, m)
        Symmetric positive semi-definite Gram matrix X.T @ X (or k(X, X)).
    rank : None, int or float
        if None or 0, the directions above the tolerance are kept
        (with thin=True and rank=0, all the min(snap_matrix_shape) ones)
        if 0 < rank < 1, it is used as the percentage of the energy that
        should be kept, and the rank is computed accordingly
        if int, the rank is kept as given (zeroed directions included)
    opt_trunc : bool
        if True the rank is the optimal hard threshold of Gavish and Donoho,
        and rank is ignored
    snap_matrix_shape : tuple of int
        Shape (N, m) of the data X the Gram matrix was formed from. It sets
        the tolerance (see ``clip_singular_values``), min_dim and the aspect
        ratio of the optimal truncation.
    thin : bool
        if True and rank is 0, min_dim directions are kept, those below the
        tolerance included

    Returns
    -------
    v : numpy.ndarray, of size (m, r)
        Eigenvectors of the Gram matrix (right singular vectors of X), by
        decreasing singular value
    s : numpy.ndarray, of size (r, )
        The singular values, 0 for the directions below the tolerance
    s_inv : numpy.ndarray, of size (r, )
        1 / s, and 0 where s = 0
    rank : int
        The kept rank r
    """
    min_dim = min(snap_matrix_shape[0], snap_matrix_shape[1])

    with _blas_thread_limit():
        lambd, v = np.linalg.eigh(covariance_matrix)

    lambd = np.flip(lambd)
    v = np.flip(v, 1)
    lambd[lambd < 0] = 0 # Removing just the negative values for now
    s = np.sqrt(lambd)
    limit        = clip_singular_values(snap_matrix_shape, s, "snap")
    keep         = s > limit
    s[~keep]     = 0
    lambd[~keep] = 0

    if opt_trunc:
        if snap_matrix_shape[0] <= snap_matrix_shape[1]:
            beta = snap_matrix_shape[0]/snap_matrix_shape[1]
        else:
            beta = snap_matrix_shape[1]/snap_matrix_shape[0]
        omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
        tau = np.median(s) * omega
        rank = np.sum(s > tau)
    else:
        if rank is None:
            rank = keep.sum()
        elif rank == 0:
            if thin:
                rank = min_dim
            else:
                rank = keep.sum()
        elif 0 < rank < 1:
            rank = np.searchsorted(
                np.cumsum(s**2 / (s**2).sum()), rank) + 1

    s = s[:rank]
    s_inv = np.zeros(s.shape)
    s_inv[keep[:rank]] = 1.0 / s[keep[:rank]]
    v = v[:, :rank]

    return v, s, s_inv, rank

