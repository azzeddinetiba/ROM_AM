from scipy.linalg import logm, expm
import numpy as np
from rom_am.pod import POD
from rom_am import _parallel
from scipy.optimize import nnls
from functools import partial


def log_A(A, At, exp = False):
    if exp:
        return logm(At @ np.linalg.inv(A))
    else:
        return At - A

def exp_A(A, At, exp = False):
    if exp:
        return expm(At) @ A
    else:
        return A + At

def log_U(U, Ut) -> np.array:

    N = U.shape[0]

    prod = POD()
    u, _, rh = prod.decompose(Ut.T @ U,)
    procr = np.linalg.multi_dot((Ut, u, rh))
    L = (np.eye(N) - U @ U.T) @ (procr)

    prod2 = POD()
    q, sig, vh = prod2.decompose(L, thin=True)

    return np.linalg.multi_dot((q, np.diag(np.arcsin(sig)), vh))

def exp_U(U, delt):

    prod = POD()
    q, sig, vh = prod.decompose(delt, thin=True)

    return np.linalg.multi_dot((U, vh.T, np.diag(np.cos(sig)), vh)) + np.linalg.multi_dot((q, np.diag(np.sin(sig)), vh))

def _product_dist(product, alg, compute_calibration=False):
    """Grassmann distance and optional calibration from the product ``V.T @ U`` of two bases."""
    u, sig, vh = POD().decompose(product, thin=True, alg=alg)
    calib = u @ vh if compute_calibration else None
    return np.sqrt(np.sum(np.arccos(sig[sig < 1])**2)), calib


def angles(U, V, alg=None, compute_calibration=False):
    alg = _determine_pod_alg_square_matrices(alg, U.shape[1])
    prod = POD()
    u, sig, vh = prod.decompose(V.T @ U, thin=True, alg=alg)
    calib = None
    if compute_calibration:
        calib = u @ vh

    return np.arccos(sig[sig<1]), calib

def dist(U, V, alg=None, compute_calibration=False):
    angles_, calib = angles(U, V, alg, compute_calibration)
    return np.sqrt(np.sum(angles_**2)), calib


def minDistBase(bases_list, measureBase, njobs=1, alg=None, compute_calibration=False):
    """Grassmann distances from ``measureBase`` to each basis, and optionally the calibrations.

    The products ``measureBase.T @ base`` are computed first, with BLAS's default threads:
    they depend on memory bandwidth, which hyperthreads help. Only their small r x r
    decompositions run under the SVD thread limit. ``alg`` as in
    ``_determine_pod_alg_square_matrices``. With ``alg="svd"`` and JAX available, all the
    products go through one batched JIT SVD; otherwise they are mapped with
    ``_parallel._map_small_decompositions`` (``njobs`` applies there).
    """
    alg = _determine_pod_alg_square_matrices(alg, measureBase.shape[1])
    products = [measureBase.T @ base for base in bases_list]

    # ------ [Distances and calibrations] : JAX with JIT --------
    if _parallel._use_batched_svd(alg, products):
        with _parallel._blas_thread_limit():
            sigs, calibs = (np.asarray(a) for a in _parallel._batched_svd_calibrations(np.stack(products)))
        dists = np.array([np.sqrt(np.sum(np.arccos(sig[sig < 1])**2)) for sig in sigs])
        calibs = list(calibs) if compute_calibration else [None] * len(bases_list)

    # ------ [Distances and calibrations] : plain loop, free-threading or multiprocessing --------
    else:
        dists_and_calibs = _parallel._map_small_decompositions(
            partial(_product_dist, alg=alg, compute_calibration=compute_calibration),
            products, njobs)
        dists, calibs = zip(*dists_and_calibs)
        dists = np.array(list(dists))
        calibs = list(calibs)
    id_ = np.argmin(dists)
    return id_, dists[id_], dists, calibs

def rank1_update(basis:np.ndarray, new_vectors: np.ndarray, stepsize = None):
    """Updating the basis matrix using GROUSE 1 rank update

    Parameters
    ----------
    base        : numpy.ndarray
                 Current basis matrix, of shape (n, r)
    new_vectors : numpy.ndarray
                 New observed vectors, of shape (n, m)
    Returns
    ----------

    """

    # w = basis.T @ new_vectors
    # p = basis @ w
    # r = new_vectors - p
    # r_norm = np.linalg.norm(r)
    # p_norm = np.linalg.norm(p)

    # if stepsize is None:
    #     stepsize_ = np.arcsin(r_norm/p_norm)
    # else:
    #     if stepsize == "complete":
    #         stepsize_ = np.arcsin(r_norm/np.linalg.norm(new_vectors))
    #     else:
    #         stepsize_ = stepsize * (r_norm * p_norm)

    # w_norm = np.linalg.norm(w)
    # coeff1 = (np.cos(stepsize_) - 1) / p_norm
    # coeff2 = np.sin(stepsize_) / r_norm
    # basis += (coeff1 * p + coeff2 * r) @ (w.T / w_norm)
    # Work with 1D arrays to avoid 2D broadcasting overhead
    v = new_vectors.ravel()
    w = basis.T @ v          # (r,)
    p = basis @ w            # (n,)
    r = v - p                # (n,)

    # Norms via dot products (faster than np.linalg.norm for real 1D arrays)
    r_norm = np.sqrt(np.dot(r, r))
    p_norm = np.sqrt(np.dot(p, p))

    if stepsize is None:
        stepsize_ = np.arcsin(r_norm / p_norm)
    else:
        if stepsize == "complete":
            stepsize_ = np.arcsin(r_norm / np.sqrt(np.dot(v, v)))
        else:
            stepsize_ = stepsize * (r_norm * p_norm)

    w_norm = np.sqrt(np.dot(w, w))
    coeff1 = (np.cos(stepsize_) - 1) / p_norm
    coeff2 = np.sin(stepsize_) / r_norm

    # Build direction vector in-place (reuse p and r buffers)
    p *= coeff1
    r *= coeff2
    p += r  # p is now the combined direction

    # Build scale vector in-place (reuse w buffer)
    w *= (1.0 / w_norm)

    # Rank-1 update via outer product
    basis += np.outer(p, w)

def cnvx_nnls(z, Z, ksi=1e5, mu=None):
    """Solving a non negative linear square problem
    min || Z w - z ||
    with the constraint of w_i > 1 for all i
    This uses scipy.optimize 's nnls function

    Parameters
    ----------
    z : numpy.ndarray
        Right hand vector, of shape (k, 1)
    Z : numpy.ndarray
        Matrix Z as shown above, of shape (k, p)
    ksi: float
        Value of Penalization parameter ksi_ to enforce \Sum w_i = 1
        where ksi_ = ksi * tr(Z.T Z)/dim(w)
        Default : 1e5
    mu: None or float
        Value of Tikhonov regularization parameter, thus solving
        min || Z w - z || + lambda || w ||
        where lambda = mu * tr(Z.T Z)/dim(w)
        Default : None
    Returns
    ----------
    w : numpy.ndarray, size (p, )
        solution of the constrained nnls problem

    """

    k = Z.shape[1]
    ksi_ = ksi * np.trace(Z.T @ Z)/k

    Zaug = np.vstack((Z, np.sqrt(ksi_) * np.ones((1, k))))
    zaug = np.vstack((z, np.array([[np.sqrt(ksi_)]])))

    if mu is not None:
        mu_ = mu * np.trace(Zaug.T @ Zaug)/k
        Zaug = np.vstack((Zaug, mu_ * np.eye(k)))
        zaug = np.vstack((zaug, np.zeros((k, 1))))

    w, _ = nnls(Zaug, zaug.ravel())

    return w

def _determine_pod_alg_square_matrices(alg, size_):
    """Algorithm for the small square products of bases (angles, calibrations).

    """
    if alg is None:
        alg = "snap"
    else:
        assert (alg == "svd" or alg == "snap"), "The algorithm chosen must be `snap` or `svd`"
    return alg
