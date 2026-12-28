"""Linear algebra helpers: singular value tolerance and the algorithm for small square products.

Imports nothing from rom_am, so ``pod`` and ``_parallel`` can import it.
"""
import numpy as np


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


def _determine_pod_alg_square_matrices(alg, size_):
    """Algorithm for the small square products of bases (angles, calibrations).

    """
    if alg is None:
        alg = "snap"
    else:
        assert (alg == "svd" or alg == "snap"), "The algorithm chosen must be `snap` or `svd`"
    return alg
