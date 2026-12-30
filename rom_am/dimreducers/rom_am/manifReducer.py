from __future__ import annotations
import numpy as np
from rom_am.pod import POD
from rom_am.rom import ROM
from rom_am.dimreducers.rom_DimensionalityReducer import *
from rom_am.dimreducers.rom_am.podReducer import PodReducer
from rom_am.utils import riemannian
from scipy.interpolate import RBFInterpolator


class ManifInterpReducer(RomDimensionalityReducer):

    def __init__(self, latent_dim, m = 2) -> None:
        super().__init__(latent_dim)
        self.parametric = True
        self.weights = None
        self.calibrationQ = None
        self.pod = None
        self._m = m
        self.nx = None

    def train(self, bases_list: list[PodReducer], params, map_used=None, normalize=True, center=True, alg="svd", to_copy=True, to_copy_order='F', refP=0, kernel='thin_plate_spline', epsilon=None,
              precomp_mean=None,
              precomp_std=None):

        ## Checks -----------------------------------------------------------------------------------------------------------------------
        self._p = len(bases_list)
        assert (self._p != 0), "The list of bases is empty. "
        assert (
            self._p == params.shape[1]), "The number of parameter points is different than the fed bases. "
        self.high_dim = bases_list[0].high_dim
        for i in range(self._p):
            assert (self.latent_dim ==
                    bases_list[i].latent_dim), "The latent dimension of the input base is different than the target latent dimension. "
            assert (
                self.high_dim == bases_list[i].high_dim), "All the input bases should belong to the same high dimensional space. "
        ##  -----------------------------------------------------------------------------------------------------------------------

        self.pod = POD()
        self.rom = ROM(self.pod)
        self.rom.nx = bases_list[0].rom.nx
        assert (0 <= refP < self._p), "The reference basis index is out of range. "
        iref = refP
        self.reducRef = bases_list[iref]
        stacked_U_log = np.empty(
            (self._p, self.high_dim, self.latent_dim))
        # stacked_romNorms = np.empty(
        #     (self.high_dim, self._p))
        # stacked_romMeans = np.empty(
        #     (self.high_dim, self._p))

        stacked_U_log[iref, :, :] = np.zeros((self.high_dim, self.latent_dim))
        # stacked_romNorms[:, iref] = bases_list[iref].rom.snap_norms
        # stacked_romMeans[:, iref] = bases_list[iref].rom.mean_flow
        for i in np.delete(np.arange(0, self._p), iref):
            stacked_U_log[i, :, :] = riemannian.log_U(
                bases_list[iref].pod.modes, bases_list[i].pod.modes)
            # stacked_romNorms[:, i] = bases_list[i].rom.snap_norms
            # stacked_romMeans[:, i] = bases_list[i].rom.mean_flow

        if precomp_std is not None:
            self.rom.normalize_ = True
            self.rom.normalization = "norm"
            # self.rom.snap_norms = stacked_romNorms.mean(axis=1)
            self.rom.snap_norms = precomp_std.copy()
            self.rom.zeroIds = np.argwhere(np.isclose(
                self.rom.snap_norms, 0, atol=1e-12)).ravel()
            self.rom.snap_norms = np.where(np.isclose(
                self.rom.snap_norms, 0, atol=1e-12), 1, self.rom.snap_norms)

        if precomp_mean is not None:
            self.rom.center_ = True
            # self.rom.mean_flow = stacked_romMeans.mean(axis=1)
            self.rom.mean_flow = precomp_mean.copy()

        # TODO normalize params ? same normalization as in regressors ?
        self.f_U = RBFInterpolator(
            params.T, stacked_U_log, kernel=kernel, epsilon=epsilon)
        # self.f_U = make_pipeline(MaxAbsScaler(),
        #     PolynomialFeatures(1), Ridge(alpha=1e-8))
        # self.f_U.fit(params.T, stacked_U_log.reshape(self._p, -1))

    def predictNewModes(self, new_mu:None, 
                              bases_list: list[PodReducer]=None,
                              preComputed_basis=None,
                              njobs=1,
                              alg=None,
                              compute_calibration=False,
                              aligned_high_accuracy=False):
        """Set the basis of an unseen parameter, and the weights and calibrations of the local bases.

        The basis is interpolated on the Grassmann manifold, in the tangent space at the
        reference basis chosen in ``train`` (or it is given by ``preComputed_basis``). It is stored
        in ``self.pod.modes``, and used from then on by ``encode`` and ``decode``.

        The Grassmann distances d_i from this basis to the local bases give the normalized
        inverse-distance weights ``d_i**(-m) / sum_j(d_j**(-m))``, stored in ``self.weights``
        (``m`` is given to the constructor).

        Parameters
        ----------
        new_mu : numpy.ndarray, of size (k, 1), or None
            The unseen parameter point, k being the number of parameters. If there are more
            columns, only the first one is used. Ignored, and can be None, if
            ``preComputed_basis`` is given.
        bases_list : list of PodReducer
            The p local bases the distances are measured to: those given to ``train``, and
            possibly others added since. Required, despite its default value.
        preComputed_basis : numpy.ndarray, of size (n, r), or None, optional
            Basis to use instead of the interpolated one, with orthonormal columns. It is
            stored without being copied.
            Default : None
        njobs : int, optional
            Worker processes for the small decompositions (see ``utils.riemannian.minDistBase``).
            Default : 1
        alg : str or None, optional
            Algorithm of the small decompositions, "svd" or "snap". None gives "snap".
            Default : None
        compute_calibration : bool, optional
            If True, the calibrations are computed with the distances.
            Default : False
        aligned_high_accuracy : bool, optional
            If True, the small principal angles are computed accurately (see
            ``utils.riemannian.angles``). It is slower. It matters when the new basis nearly
            matches a local one, for example at a training parameter (see Notes).
            Default : False

        Returns
        -------
        calibs : list of numpy.ndarray, each of size (r, r), or of None
            For each local basis U_i, the orthogonal matrix Q_i that best aligns it with the new
            basis U: ``Q_i @ a`` are the coordinates in U of the local coordinates ``a``. A list
            of None if ``compute_calibration`` is False.

        Notes
        -----
        Predicted bases that have a near-zero distance to the local bases can results in NaN weights.
        """
        if preComputed_basis is not None:
            U_pred = preComputed_basis
        else:
            U_pred = riemannian.exp_U(self.reducRef.pod.modes,
                                self.f_U(new_mu.T)[0, :, :]
                                #  self.f_U.predict(new_mu.T).reshape(self.high_dim, self.latent_dim)
                                )
        self.pod.modes = U_pred

        idClosestBase, _, distsToPredictedBase, calibs = riemannian.minDistBase(
            [a.pod.modes for a in bases_list],
            U_pred, njobs=njobs, alg=alg,
            compute_calibration=compute_calibration,
            aligned_high_accuracy=aligned_high_accuracy)
        self.weights = distsToPredictedBase**(-self._m)
        self.weights /= np.sum(self.weights)

        #self._orientationsAdjustment(bases_list, idClosestBase, already_computed_calibs=calibs)

        return calibs


    def _orientationsAdjustment(self, bases_list: list[PodReducer], idClosestBase, already_computed_calibs=None):
        invert_calibs = False
        if already_computed_calibs is not None:
            invert_calibs = True
            if already_computed_calibs[0] is None:
                invert_calibs = False
        for i in range(self._p):
            if i == idClosestBase:
                continue
            for j in range(self.latent_dim):
                condition = np.dot(bases_list[idClosestBase].pod.modes[:, j], bases_list[i].pod.modes[:, j]) < 0
                if condition:
                    bases_list[i].pod.invertOrientation(j)
                    if invert_calibs:
                        already_computed_calibs[i][:, j] *= -1
            bases_list[i].pod.fillInvertedModesAccumulated()


    def encode(self, new_data, high_dim = False, invertModesAccumulated=False):

        # TODO: invertedModes
        # if high_dim or self.map_mat is None:
        interm = self.rom.normalize(self.rom.center(new_data))
        if invertModesAccumulated:
            encoded_ = self.pod.project_inverted_accumulated(interm)
        else:
            encoded_ = self.pod.project(interm)
        # else:
        #     interm = self.rom.normalize(self.rom.center(
        #         new_data, self.map_mat), self.map_mat)
        #     encoded_ = self.mapped_modes.T @ interm

        return encoded_

    def decode(self, new_data, high_dim=False, invertModesAccumulated=False):
        try:
            if invertModesAccumulated:
                interm = self.pod.inverse_project_inverted_accumulated(new_data)
            else:
                interm = self.pod.inverse_project(new_data)
            return self.rom.decenter(self.rom.denormalize(interm))
        except:
            raise Exception(
                "The basis for the unseen parameter is still not computed, ’predictNewModes’ should be called.")

    def _call_POD_core(self, ):
        return POD()
