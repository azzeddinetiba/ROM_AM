"""Riemannian tools: matrix and Grassmann logarithms and exponentials, principal angles,
Grassmann distances (with calibrations) and the GROUSE rank-1 update on the Grassmannian.

Imports ``pod`` and ``_parallel``; the other ``rom_am.utils`` modules import nothing from rom_am.
"""
from scipy.linalg import logm, expm
import numpy as np
from rom_am.pod import POD
from rom_am import _parallel
from rom_am.utils.linalg import determine_pod_alg_square_matrices
from functools import partial
import warnings

_SNAP_FALLBACK_WARNING = (
    "snap could not resolve every singular direction of some products of bases (singular "
    "values below sqrt(n * eps) * s_max, see utils.linalg.clip_singular_values): their "
    "calibrations were recomputed with svd. alg='svd' avoids decomposing them twice.")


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

def _calibration_decomposition(product, alg, thin):
    """POD of a product of bases for a calibration ``u @ vh``, falling back from snap to svd.

    A calibration needs every singular direction: when snap sets some singular value to 0
    (below its tolerance, see ``utils.linalg.clip_singular_values``), the product is
    decomposed again with svd, with the same ``thin``. Returns ``u, s, vh, fell_back``.
    """
    pod_ = POD()
    u, s, vh = pod_.decompose(product, thin=thin, alg=alg)
    # Zeroed singular values are at the end of s (decreasing order). We can check using s[-1]
    if alg == "snap" and (pod_.kept_rank < min(product.shape) or (s.size and s[-1] == 0)):
        u, s, vh = POD().decompose(product, thin=thin, alg="svd")
        return u, s, vh, True
    return u, s, vh, False


def _warn_snap_fallback(n_fallbacks):
    """One warning per call when some calibrations fell back from snap to svd."""
    if n_fallbacks:
        warnings.warn(_SNAP_FALLBACK_WARNING, RuntimeWarning, stacklevel=3)


def _product_dist(product, alg, compute_calibration=False, complement_projection=None, aligned_high_accuracy=False):
    """Grassmann distance, optional calibration and fall-back flag from the product ``V.T @ U``.

    The distance alone needs no fall back: a singular value set to 0 by snap gives an angle
    of pi/2, at most sqrt(n * eps) away from the true one.

    With ``aligned_high_accuracy``, ``complement_projection`` is required: the projection
    given by ``_complement_projection``, or its R factor (see ``_complement_r_factor``).
    """

    angles, calibration, fell_back = _angles_calibrations_from_product(product, alg, compute_calibration,
                                                                       complement_projection=complement_projection,
                                                                       aligned_high_accuracy=aligned_high_accuracy)
    distance                       = _dist_from_angles(angles)

    return distance, calibration, fell_back


def _complement_projection(U, V, product):
    """Projection of one basis on the orthogonal complement of the other, from ``product = V.T @ U``.

    Its singular values are the sines of the principal angles. The basis with the fewest
    columns is projected, so that there is one sine per angle.
    """
    return U - V @ product if U.shape[1] <= V.shape[1] else V - U @ product.T


def _complement_r_factor(U, V, product):
    """R factor of the QR of ``_complement_projection``: the same singular values, in a small matrix."""
    return np.linalg.qr(_complement_projection(U, V, product), mode="r")


def _angles_from_singvals(sig, mu=None):
    """Principal angles, in increasing order, from their cosines and optionally their sines.

    ``sig`` (cosines) and ``mu`` (sines) are singular values, in decreasing order on the last
    axis. With ``mu``, the angles below pi/4 are computed from their sines.
    """
    # Rounding can give cosines slightly above 1: they are clipped to 1.
    angles_ = np.arccos(np.minimum(sig, 1.))
    if mu is not None:  # The more accurate computation of the angle is required
        # The singular values of the projection on the complement space are
        # mu = sqrt(1 - sig**2). Hence, theta_k = arcsin(mu).
        # Since arcsin will be applied here, the angles will be in descending order, 
        # so we have to flip them.
        angl_by_sin = np.arcsin(np.minimum(mu, 1.))[..., ::-1]
        angles_     = np.where(sig ** 2 >= 0.5, angl_by_sin, angles_)
    return angles_


def _angles_calibrations_from_product(product, alg, compute_calibration,
                                      U=None, V=None, complement_projection=None,
                                      aligned_high_accuracy=False):
    """Principal angles, optional calibration and fall-back flag from the product ``V.T @ U``.

    With ``aligned_high_accuracy``, the sines are the singular values of
    ``complement_projection`` (or of its R factor). If it is None, it is computed from U and V,
    only when some angle is below pi/4.
    """
    sig, calibration, fell_back = _singvals_calibrations_from_products(product, alg, compute_calibration)

    # The sines of the angles to be computed if more accuracy is needed for small angles
    mu = None
    if aligned_high_accuracy and (sig ** 2 >= 0.5).any():
        if complement_projection is None:
            complement_projection = _complement_projection(U, V, product)
        _, mu, _ = POD().decompose(complement_projection, thin=True, alg="svd")

    return _angles_from_singvals(sig, mu), calibration, fell_back


def _singvals_calibrations_from_products(product, alg, compute_calibration):
    """Singular values, optional calibration and fall-back flag of the product ``V.T @ U``.

    The callers issue the fall-back warning, once for all their products.
    """
    if compute_calibration:
        u, sig, vh, fell_back  = _calibration_decomposition(product, alg, thin=True)
        calibration            = u @ vh
    else:
        u, sig, vh             = POD().decompose(product, thin=True, alg=alg)
        calibration, fell_back = None, False
    return sig, calibration, fell_back


def angles(U, V, alg=None, compute_calibration=False, aligned_high_accuracy=False):
    """Principal angles between the bases U and V, and optionally the calibration.

    Parameters
    ----------
    U : numpy.ndarray, of size (n, p)
        First basis, with orthonormal columns.
    V : numpy.ndarray, of size (n, q)
        Second basis, with orthonormal columns.
    alg : str or None, optional
        Algorithm decomposing the small product ``V.T @ U``: "svd" or "snap".
        None gives "snap" (see ``determine_pod_alg_square_matrices``).
        Default : None
    compute_calibration : bool, optional
        If True, the calibration ``u @ vh`` is computed from the SVD
        ``V.T @ U = u @ diag(sig) @ vh``. With snap, the product falls back to svd when
        snap cannot resolve all its singular directions (a RuntimeWarning says so).
        Default : False
    aligned_high_accuracy : bool, optional
        If True, the angles below pi/4 are computed from their sines instead of their
        cosines (see Notes). It is slower: it adds the SVD of an (n, min(p, q)) matrix.
        Default : False

    Returns
    -------
    angles_ : numpy.ndarray, of size (min(p, q), )
        Principal angles in radians, in [0, pi/2], in increasing order.
    calibration : numpy.ndarray, of size (q, p), or None
        The calibration, None if ``compute_calibration`` is False.

    Notes
    -----
    The cosines of the angles are the singular values of ``V.T @ U``. Since
    cos(theta) = 1 - theta**2 / 2 + ..., arccos cannot resolve the angles below about
    sqrt(eps), 1e-8 in double precision. The sines are the singular values of the residual
    ``U - V @ V.T @ U`` (roles of U and V swapped if p > q), and arcsin is accurate for small
    angles [1].

    ``aligned_high_accuracy`` does not change the angles above pi/4. Near pi/2, "svd" is
    more accurate than "snap", which loses the smallest cosines.

    References
    ----------
    [1] A. V. Knyazev and M. E. Argentati, Principal angles between subspaces in an
    A-based scalar product: algorithms and perturbation estimates, SIAM Journal on
    Scientific Computing, 23(6), 2008-2040, 2002.
    """
    alg   = determine_pod_alg_square_matrices(alg, U.shape[1])
    V_T_U = V.T @ U

    angles_, calibration, fell_back = _angles_calibrations_from_product(
        V_T_U, alg, compute_calibration, U, V, aligned_high_accuracy=aligned_high_accuracy)
    _warn_snap_fallback(fell_back)

    return angles_, calibration

def _dist_from_angles(angles_):
    """Grassmann distance: 2-norm of the principal angles."""
    distance = np.sqrt(np.sum(angles_**2, axis=-1))
    return distance

def dist(U, V, alg=None, compute_calibration=False, aligned_high_accuracy=False):
    """Grassmann distance between the bases U and V, and optionally the calibration.

    The distance is the 2-norm of the principal angles, ``sqrt(sum(theta_k**2))``.

    Parameters
    ----------
    U, V, alg, compute_calibration
        As in ``angles``.
    aligned_high_accuracy : bool, optional
        As in ``angles``. Useful for nearly identical subspaces, whose distance is otherwise
        not resolved below about 1e-8. It is slower.
        Default : False

    Returns
    -------
    distances_ : float
        The Grassmann distance.
    calibration_ : numpy.ndarray or None
        The calibration, None if ``compute_calibration`` is False.
    """

    angles_, calibration_ = angles(U, V, alg, compute_calibration, aligned_high_accuracy)
    distance_             = _dist_from_angles(angles_)

    return distance_, calibration_


def minDistBase(bases_list, measureBase, njobs=1, alg=None, compute_calibration=False, aligned_high_accuracy=False):
    """Grassmann distances from ``measureBase`` to each basis, and optionally the calibrations.

    Parameters
    ----------
    bases_list : list of numpy.ndarray, each of size (n, p)
        Bases with orthonormal columns.
    measureBase : numpy.ndarray, of size (n, q)
        Basis the distances are measured from, with orthonormal columns.
    njobs : int, optional
        Worker processes for the small decompositions, as in
        ``_parallel._map_small_decompositions``. Not used by the JAX route (see Notes).
        Default : 1
    alg : str or None, optional
        As in ``angles``.
    compute_calibration : bool, optional
        As in ``angles``. With snap, one RuntimeWarning is issued if some products had to be
        decomposed again with svd.
        Default : False
    aligned_high_accuracy : bool, optional
        As in ``angles``. Useful when some bases are nearly identical to ``measureBase``: their
        distances are otherwise not resolved below about 1e-8. It is slower: it adds the QR of
        an (n, min(p, q)) matrix per basis.
        Default : False

    Returns
    -------
    id_ : int
        Index of the closest basis.
    distance : float
        Its distance.
    distances : numpy.ndarray, of size (len(bases_list), )
        The distance to each basis.
    calibrations : list of numpy.ndarray or None
        The calibration of each basis, None if ``compute_calibration`` is False.

    Notes
    -----
    The products ``measureBase.T @ base`` are computed first, with BLAS's default threads:
    they depend on memory bandwidth, which hyperthreads help. Only their small
    decompositions run under the SVD thread limit. With ``alg="svd"``, JAX available and
    products of the same shape, they go through one batched JIT SVD; otherwise they are
    mapped with ``_parallel._map_small_decompositions``.

    With ``aligned_high_accuracy``, the projections on the complement are reduced to their
    small R factors, which have the same singular values, and only these are decomposed with
    the products. The QRs run in this process whatever ``njobs`` because sending (n, p) 
    matrices to worker processes costs more than it saves.
    """
    alg       = determine_pod_alg_square_matrices(alg, measureBase.shape[1])
    products  = [measureBase.T @ base for base in bases_list]
    r_factors = [None] * len(bases_list)
    if aligned_high_accuracy:
        # To compute the sines of the angles, the R factors of the projection on the complement of V are needed
        r_factors = _parallel._map_small_decompositions(
            partial(_complement_r_factor, V=measureBase), bases_list, 1, product=products)

    # ------ [Distances and calibrations] : JAX with JIT --------
    if _parallel._use_batched_svd(alg, products):
        mus = None
        with _parallel._blas_thread_limit():
            sigs, calibrations = (np.asarray(a) for a in _parallel._batched_svd_calibrations(np.stack(products)))
            if aligned_high_accuracy:
                mus            = np.asarray(_parallel._batched_svd_calibrations(np.stack(r_factors))[0])
        distances              = _dist_from_angles(_angles_from_singvals(sigs, mus))
        calibrations           = list(calibrations) if compute_calibration else [None] * len(bases_list)

    # ------ [Distances and calibrations] : plain loop, free-threading or multiprocessing --------
    else:
        dists_and_calibs = _parallel._map_small_decompositions(
            partial(_product_dist, alg=alg, compute_calibration=compute_calibration,
                    aligned_high_accuracy=aligned_high_accuracy),
            products, njobs, complement_projection=r_factors)
        distances, calibrations, fell_back = zip(*dists_and_calibs)
        distances                          = np.array(list(distances))
        calibrations                       = list(calibrations)
        _warn_snap_fallback(sum(fell_back))

    id_ = np.argmin(distances)

    return id_, distances[id_], distances, calibrations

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
