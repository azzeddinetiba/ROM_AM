import numpy as np
import collections
from rom_am.regressors.polynomialRegressor import PolynomialRegressor
from rom_am.regressors.polynomialLassoRegressor import PolynomialLassoRegressor
from rom_am.regressors.skNNRegressor import SKNNRegressor
from rom_am.dimreducers.rom_DimensionalityReducer import RomDimensionalityReducer
from rom_am.dimreducers.rom_am.podReducer import PodReducer
from rom_am.dimreducers.rom_am.manifReducer import ManifInterpReducer
from rom_am.regressors.rbfRegressor import RBFRegressor
from rom_am.regressors.polynomialDynamicalRegressor import PolynomialDynamicalRegressor
import pickle
import copy
from scipy.spatial import KDTree
from sklearn.preprocessing import MinMaxScaler
from rom_am import _parallel
from rom_am.utils.riemannian import rank1_update, angles, _calibration_decomposition, _warn_snap_fallback
from rom_am.utils.linalg import determine_pod_alg_square_matrices
from rom_am.rpod import _compute_past
import time
from importlib.metadata import version
import os
import warnings
from functools import partial

def _product_calibration(product, alg):
    """Calibration ``u @ vh`` of a product of bases, dropping null directions (``thin=False``),
    and whether it fell back from snap to svd (see ``utils.riemannian._calibration_decomposition``)."""
    u, _, vh, fell_back = _calibration_decomposition(product, alg, thin=False)
    return u @ vh, fell_back


class TrackedParamDynSurrogate:
    r"""Parametric, online-adaptive surrogate using online data.

    It predicts the state ``x_k = f(x_{k-1}, u_k)`` from the previous state and the control
    input (the external system), in reduced coordinates (see Notes). Offline, ``train`` 
    builds one POD basis and one regressor per parameter point. At an unseen parameter, 
    the state basis is interpolated on the Grassmann manifold (see ``ManifInterpReducer``), 
    and the predictions of the local regressors, rotated to this basis by their calibrations, 
    are averaged with inverse-distance weights.

    Online, each ``augmentData`` call adds a snapshot, which can trigger:

    - a retraining: a new regressor is fitted on the online snapshots. Its prediction is
      blended with that of the local regressors, as
      ``(1 - omega0) * local + omega0 * new``.
    - a basis update (``updateBasis=True``): the current basis and the new regressor join the
      local ones, and the basis tracked from the online states becomes the current one.

    Parameters
    ----------
    maxLen : int, optional
        Maximum number of online snapshots kept for the retrainings; the oldest are dropped.
        Default : 6900
    reTrainThres : int, optional
        A retraining occurs when more than ``reTrainThres`` snapshots were added since the last
        retraining or basis update. With ``updateBasis``, it must not exceed ``updateThres``
        (see Notes).
        Default : 240
    parametric : bool, optional
        aa.
        Default : False
    updateBasis : bool, optional
        If True, a copy of the state basis is updated with each new state snapshot, and
        periodically replaces the current basis.
        Default : False
    updateThres : int, optional
        With ``updateBasis``, a basis update occurs when more than ``updateThres`` snapshots
        were added since the last one.
        Default : 300
    updateOmega : bool, optional
        If True, each retraining brings ``omega0`` closer to 1, by 30% of the remaining gap.
        It starts at 0.5, and returns to it at each basis update. No effect with
        ``automatic_weight``, which overrides it.
        Default : False
    njobs_online : int, optional
        Worker processes for the distances and calibrations. Values other than 1 issue a
        RuntimeWarning, as they are often slower. Ignored on free-threaded Python.
        Default : 1
    alg_square_matrices : str or None, optional
        Algorithm decomposing the small products of bases (distances and calibrations), "svd"
        or "snap". None gives "snap".
        Default : None
    m : int or float, optional
        Exponent of the inverse-distance weights ``d_i**(-m)`` of the local bases: the larger,
        the more the closest basis dominates.
        Default : 2
    update_omega_with_basis : bool, optional
        aa.
        Default : False
    automatic_weight : bool, optional
        If True, ``omega0`` is set at each retraining and basis update from the ratio x of the
        number of online snapshots kept to the smallest number of training snapshots per
        parameter: ``omega0 = tanh(5 * x / eps_for_automatic_weight)``. While x < 0.5, the bases
        added online also get a zero weight.
        Default : False
    automatic_weight_at_retrain : bool, optional
        aa.
        Default : False
    eps_for_automatic_weight : float, optional
        With ``automatic_weight``, the larger it is, the more slowly ``omega0`` grows with the
        online data.
        Default : 2.
    output_folder : str or None, optional
        Folder for the retraining and basis update instants and timings (.npy files), relative
        to the working directory. It is created if needed. None gives "coSimData".
        Default : None
    aligned_high_accuracy : bool, optional
        If True, the small principal angles between bases are computed accurately (see
        ``utils.riemannian.angles``), for the weights of the local bases and for
        ``recursive_angles``. It is slower. Useful when the current basis nearly matches a local
        one, for example at a training parameter: the weights can otherwise be NaN.
        Default : False

    Attributes
    ----------
    trainIn, trainOut : collections.deque
        Reduced inputs and outputs of the online snapshots, the most recent first.
    reducState : ManifInterpReducer
        Reducer of the state, with the current basis and the weights of the local bases.
    reducStateLocals : list
        Reducers of the local bases: one per training parameter, then one per basis update.
    regressor : list
        The regressor of each local basis.
    new_regressor : object or None
        Regressor fitted by the last retraining, None before it and after a basis update.
    omega0 : float
        Weight of ``new_regressor`` in the predictions, in [0, 1].
    calibrationQs : list of numpy.ndarray
        Matrices rotating the coordinates in each local basis to the current one.
    sendSignalBasis : numpy.ndarray or None
        After an ``augmentData`` call that updated the basis, the matrix rotating the
        coordinates in the previous basis to the new one. None after the other calls.
    recursive_angles : list of numpy.ndarray
        Principal angles between the tracked basis before and after each snapshot, filled if
        ``augmentData`` is called with ``computeAngle=True`` and ``updateBasis`` is True.
    retrain_times, update_instants : list
        Instants (``current_t`` of ``augmentData``) of the retrainings and basis updates.

    Notes
    -----
    Specifically, the form of the surrogate is 

    .. math::
        \boldsymbol{x}^{n}_{\boldsymbol{\theta}} = \widehat{F}^n_{\boldsymbol{\theta}}\!\left(\boldsymbol{x}_{\boldsymbol{\theta}}^{n-1},\,  \boldsymbol{u}^{n}\right) = \mathcal{D}^n_{\boldsymbol{\theta}}\left(\, \mathcal{I}^n_{\boldsymbol{\theta}}\left( \mathcal{E}_{ \boldsymbol{\theta}}^n\left(\boldsymbol{x}_{\boldsymbol{\theta}}^{n-1}\right), \,\,\,  \boldsymbol{u}^{n} \right)\right).

    We always assume ``reTrainThres <= updateThres``. If no retraining occurred
    since the last basis update the next ``predict`` call fails.

    Examples
    --------
    With p parameter points, the data are lists of p matrices, and ``params`` is of size (k, p):

    >>> surrog = TrackedParamDynSurrogate(updateBasis=True)
    >>> surrog.train(controls, prev_states, states, params=params, rank_state=10,
    ...              multiple_param_regressor=True)
    >>> prediction = surrog.predict(new_control, new_prev_state, params=new_param)
    >>> surrog.augmentData(new_control, new_prev_state, new_state, current_t=t)
    """

    def __init__(self, maxLen=6900, reTrainThres=240, parametric=False, updateBasis=False, updateThres=300,
                 updateOmega=False, njobs_online=1, alg_square_matrices=None, m=2, update_omega_with_basis=False,
                 automatic_weight=False, automatic_weight_at_retrain = False, eps_for_automatic_weight=2.,
                 output_folder=None, aligned_high_accuracy=False):
        self.trainIn = collections.deque(maxlen=maxLen)
        self.trainOut = collections.deque(maxlen=maxLen)
        self.maxLen = maxLen
        self.countAugment = 0
        self.countUpdate = 0
        self.reTrainThres = reTrainThres
        self.retrain_count = 0
        self.retrain_times = []
        self.update_instants = []
        self.reTrainKernel = None
        self.reTrainSmoothing = None
        self._control_latent_dim = None
        self._state_latent_dim = None
        self.param_encoder = None
        self.param_decoder = None
        self.param_regressor = None
        self.multiple_regressor = None
        self.single_regressor = None
        self._p = None
        self._predictedBasis = False
        self.hidden_layers = None
        self.new_regressor = None
        self.omega0 = 0.5
        self._omega_terms = (1-self.omega0, self.omega0)
        self.updateBasis = updateBasis
        self.updateThres = updateThres
        self.sendSignalBasis = None
        self.recursive_angles = []
        self.updateOmega = updateOmega
        self.update_omega_with_basis = update_omega_with_basis
        self.retrainingTime = []
        self.updatingBasisTime = []
        self.updatingBasisCpuTime = []
        self.retrainingCpuTime = []
        self.stacked_calib = None
        self.njobs_online = njobs_online
        if njobs_online != 1:
            warnings.warn(
                f"njobs_online={njobs_online}: the distances and calibrations will run in "
                "multiple processes (joblib loky). This might be slower than "
                "njobs_online=1 for small/moderate ranks (~100). "
                "On free-threaded Python, njobs_online is ignored.", RuntimeWarning, stacklevel=2)
        self.alg_square_matrices = alg_square_matrices
        self._m = m
        self.automatic_weight = automatic_weight
        self.automatic_weight_at_retrain = automatic_weight_at_retrain
        self.number_of_initial_snaps = 1
        self._p0 = None
        self.eps_for_automatic_weight = eps_for_automatic_weight
        self.L = None
        self.rank_one_update_times = []
        self.output_folder = output_folder
        if self.output_folder is None:
            self.output_folder = 'coSimData'
        os.makedirs("./"+self.output_folder, exist_ok=True)
        self.aligned_high_accuracy=aligned_high_accuracy

    def sigmoid(self, x, n=1, eps=0.1):
        s = int(n/2)
        a = eps*n
        e = np.exp(-(x-s)/a)
        m = (1. + e)
        return 1/m

    def train(self, controlData, prevStateData, stateData, kernel='thin_plate_spline', smoothing=9.5e-2,
              rank_state=.9999, rank_control=.9999, degree=2, controlReduc: RomDimensionalityReducer = None, epsilon=1.,
              norm=[True, True], center=[True, True], norm_regr="max", params=None, weights=None, param_encoder=False,
              param_decoder=False, param_regressor=False, multiple_param_regressor=False, hidden_layers=np.array([
            40, 40, 40]), normalization=["norm", "norm"], initAlpha=6e-3, cleanup=True, alg="svd", refP=0):

        self.single_regressor = True
        warning_text = "The data matrix should be of shape (p, N, m) with p the number of parameters"
        if multiple_param_regressor:
            self._p = params.shape[1]
            self._p0 = params.shape[1]
            self.multiple_regressor = True
            assert (multiple_param_regressor !=
                    param_regressor), "Either a single regressor or multiple regressors"
            self.single_regressor = False
            assert (isinstance(controlData, list) and isinstance(
                prevStateData, list)), warning_text
            assert (len(controlData) == self._p and len(
                prevStateData) == self._p), warning_text
        if param_decoder or param_encoder or param_regressor:
            self.param_decoder = param_decoder
            self.param_encoder = param_decoder
            self.param_regressor = param_regressor
            if param_encoder:
                assert (isinstance(controlData, list)), warning_text
                assert (len(controlData) == self._p and self._p ==
                        self._p), warning_text
            if param_decoder:
                assert (isinstance(stateData, list) and isinstance(
                    prevStateData, list)), warning_text
                assert (len(stateData) == self._p and len(
                    prevStateData) == self._p), warning_text
        self.number_of_initial_snaps = min(a.shape[1] for a in controlData)

        # print(" ----- Control Input Reduction -----")
        if controlReduc is not None:
            self.reducControl = None
            reducControl = controlReduc
            self._control_latent_dim = reducControl.latent_dim
        else:
            if isinstance(controlData, list):
                controlData_ = np.hstack(controlData)
            else:
                controlData_ = controlData
            self.reducControl = PodReducer(latent_dim=rank_control)
            self.reducControl.train(controlData_, normalize=norm[1], normalization=normalization[1],
                                 center=center[1], to_copy=False, alg="svd",)
            reducControl = self.reducControl

        # print(" ----- State Reduction -----")

        mean_ = 0
        # One Mean
        for i in range(len(stateData)):
            mean_ += np.mean(stateData[i], axis=1)
        mean_ /= len(stateData)
        # mean_ = 0. * mean_

        # One std
        # std_ = np.std(np.hstack((stateData)), axis = 1)
        std_ = np.max(np.abs(np.hstack((stateData))), axis=1)
        # std_ = np.linalg.norm(np.hstack((stateData)), axis = 1)
        # std_ = np.linalg.norm(np.hstack((stateData)), axis = 1)/np.linalg.norm(np.hstack((stateData)), axis = 1)

        reducStateLocals = []
        self.reducedPrevStateData = []
        self.reducedStateData = []
        self.reducedControlData = []
        for i in range(len(stateData)):
            reducStateLocal_ = PodReducer(latent_dim=rank_state)
            reducStateLocal_.train(stateData[i], precomp_mean=mean_, normalization=normalization[0], normalize=norm[0],
                                  precomp_std=std_, to_copy=False, alg=alg,)
            reducStateLocals.append(reducStateLocal_)
            self.reducedPrevStateData.append(
                reducStateLocal_.encode(prevStateData[i]))
            self.reducedStateData.append(reducStateLocal_.encode(stateData[i]))
            self.reducedControlData.append(reducControl.encode(controlData[i]))

        self.reducState = ManifInterpReducer(reducStateLocal_.latent_dim, m=self._m)
        self.reducState.train(reducStateLocals, params, precomp_mean=mean_,
                             precomp_std=std_, refP=refP)
        self.reducStateLocals = reducStateLocals

        # print(" ----- Regression -----")
        self.regressor = []
        self._k = params.shape[0]
        self.params = params.copy()
        self.hidden_layers = hidden_layers
        self.kernel = kernel
        self.smoothing = smoothing
        self.degree = degree
        self.epsilon = epsilon
        self.weights = weights
        self.norm_regr = norm_regr
        self.initAlpha = initAlpha

        self.train_regressions(self.kernel, initAlpha, self.degree,
                               self.epsilon, None, None, self.hidden_layers)

        if cleanup:
            self.reducedStateData = None
            self.reducedControlData = None
            self.reducedPrevStateData = None

        if False:
            scaleTree = MinMaxScaler()
            scaleTree.fit(params.T)
            self.scaleTree = scaleTree
            self.param_tree = KDTree(scaleTree.transform(params.T))

        self.version_on_training = version("rom_am")

    def augmentData(self,
                    newControlData,
                    newPrevStateData,
                    newStateData,
                    current_t=-1,
                    params=None,
                    controlReduc: RomDimensionalityReducer = None,
                    stepsize=None,
                    computeAngle=False,
                    update_method=None):
        self.sendSignalBasis = None

        if not self._predictedBasis:
            self.initialize_predictions(params, njobs=self.njobs_online, alg=self.alg_square_matrices)

        assert (
            controlReduc is not None or self.reducControl is not None), "A control input encoder is not available"
        if controlReduc is not None:
            controlCoeff = controlReduc.encode(newControlData, high_dim=False)
        else:
            controlCoeff = self.reducControl.encode(newControlData, high_dim=False)
        prevStateCoeff = self.reducState.encode(newPrevStateData)
        outStateCoeff = self.reducState.encode(newStateData)
        input_ = np.vstack((controlCoeff, prevStateCoeff))

        self.trainIn.appendleft(input_.ravel())
        self.trainOut.appendleft(outStateCoeff.ravel())

        self.countAugment += 1
        if self.countAugment > self.reTrainThres:
            self._reTrain(self.weights)
            self.retrain_count += 1
            self.retrain_times.append(current_t)
            self.countAugment = 0
            with open(self.output_folder+"/tracked_retraining_instants.npy", 'wb') as f:
                np.save(f, np.array(self.retrain_times))

        if self.updateBasis:
            self.countUpdate += 1
            if computeAngle:
                tmpBasis = self.cloneBasis.copy()
            t0 = time.time()
            if update_method is None:
                rank1_update(self.cloneBasis, self.reducState.rom.normalize(
                    self.reducState.rom.center(newStateData)), stepsize)
            else:
                if self.L is None:
                    self.L = 0.01 * np.eye(self.reducState.latent_dim)
                self.cloneBasis, self.L = _compute_past(
                    self.cloneBasis, self.L, self.reducState.rom.normalize(
                        self.reducState.rom.center(newStateData)), 0.95)
            t1 = time.time()
            self.rank_one_update_times.append(t1-t0)
            # indicator = np.linalg.norm(self.cloneBasis.T @ self.cloneBasis - np.eye(self.reducState.latent_dim))
            if computeAngle:
                self.recursive_angles.append(
                    angles(tmpBasis, self.cloneBasis, aligned_high_accuracy=self.aligned_high_accuracy)[0])

            if self.countUpdate > self.updateThres:
                if controlReduc is not None:
                    self._updateStateBasis(controlReduc, current_t)
                else:
                    self._updateStateBasis(self.reducControl, current_t)
                self.countUpdate = 0
                self.countAugment = 0

    def _reTrain(self, weights=True):
        print("=== - Retraining the Interpolator - ===")
        t0 = time.time()
        t0c = time.process_time()

        if weights:
            n = len(self.trainIn)
            weights_ = self.sigmoid(np.arange(0, n), n)[::-1]
        else:
            weights_ = None
        if self.new_regressor is None:
            self.new_regressor = self._declareRegressor(
                self.kernel, self.epsilon, self.smoothing, self.degree, self.norm_regr, self.hidden_layers)
        self.new_regressor.train(np.column_stack(self.trainIn),
                                 np.column_stack(self.trainOut), weights=weights_)
        if self.updateOmega:
            self.omega0 += 0.3*(1-self.omega0)
            self._omega_terms = (1-self.omega0, self.omega0)

        if self.automatic_weight:
            self._determine_automatic_omega()

        t1c = time.process_time()
        t1 = time.time()
        self.retrainingTime.append(t1 - t0)
        with open(self.output_folder+"/tracked_retraining_time.npy", 'wb') as f:
            np.save(f, np.array(self.retrainingTime))
        self.retrainingCpuTime.append(t1c - t0c)
        with open(self.output_folder+"/tracked_retraining_CPUtime.npy", 'wb') as f:
            np.save(f, np.array(self.retrainingCpuTime))

    def _updateStateBasis(self, controlReduc: PodReducer, current_t=-1):
        print("=== - Updating the state basis - ===")
        t0c = time.process_time()
        t0 = time.time()

        self.reducStateLocals.append(copy.deepcopy(self.reducState))
        self._p += 1
        if not self.automatic_weight:
            self.omega0 = 0.5
        self._omega_terms = (1-self.omega0, self.omega0)

        calibs = self.reducState.predictNewModes(
            None, self.reducStateLocals, self.cloneBasis.copy(), njobs=self.njobs_online,
            alg=self.alg_square_matrices, compute_calibration=True,
            aligned_high_accuracy=self.aligned_high_accuracy)

        self.regressor.append(copy.deepcopy(self.new_regressor))
        self.new_regressor = None

        self._compute_calibrations(njobs=self.njobs_online, alg=self.alg_square_matrices, already_computed_calibs=calibs)

        # for i in range(len(self.trainIn)):
        #     self.trainIn[i] = np.vstack((self.trainIn[i]
        #                                 [:controlReduc.latent_dim, [0]], self.calibrationQs[-1] @  self.trainIn[i][controlReduc.latent_dim:, [0]]))
        tmpIn = np.column_stack(self.trainIn)
        tmpIn[controlReduc.latent_dim:,
              :][self.reducStateLocals[-1].pod.invertedModes, :] *= -1
        tmpIn[controlReduc.latent_dim:,
              :] = self.calibrationQs[-1] @ tmpIn[controlReduc.latent_dim:, :]
        self.trainIn = collections.deque(tmpIn.T, maxlen=self.maxLen)

        tmpOut = np.column_stack(self.trainOut)
        tmpIn[self.reducStateLocals[-1].pod.invertedModes, :] *= -1
        self.trainOut = collections.deque(
            (self.calibrationQs[-1] @ tmpOut).T, maxlen=self.maxLen)

        self.sendSignalBasis = self.calibrationQs[-1]

        t1 = time.time()
        t1c = time.process_time()
        self.updatingBasisTime.append(t1 - t0)
        self.updatingBasisCpuTime.append(t1c - t0c)
        with open(self.output_folder+"/tracked_updating_basis_time.npy", 'wb') as f:
            np.save(f, np.array(self.updatingBasisTime))
        with open(self.output_folder+"/tracked_updating_basis_CPUtime.npy", 'wb') as f:
            np.save(f, np.array(self.updatingBasisCpuTime))

        if self.automatic_weight:
            self._determine_automatic_omega()

        self.update_instants.append(current_t)
        with open(self.output_folder+"/tracked_update_instants.npy", 'wb') as f:
            np.save(f, np.array(self.update_instants))

    def _determine_automatic_omega(self, ):
        data_ratio = len(self.trainIn)/self.number_of_initial_snaps
        if data_ratio < 0.5:
            self.reducState.weights[self._p0:] = 0
            self.reducState.weights /= np.sum(self.reducState.weights)
        self.omega0 = 2 * (self.sigmoid(data_ratio, n=.1, eps=self.eps_for_automatic_weight) - 0.5).item()
        self._omega_terms = (1-self.omega0, self.omega0)

    def _compute_calibrations(self, njobs=1, alg=None, already_computed_calibs=None):
        """Calibrate local bases, reusing supplied calibrations when available.

        ``alg=None`` means the snapshot algorithm (see ``determine_pod_alg_square_matrices``);
        with ``alg="svd"`` and JAX available (see ``ROM_AM_SVD_BACKEND``), one batched JIT SVD is used.
        Otherwise see ``_parallel._map_small_decompositions``. Every path shares POD's temporary,
        process-wide BLAS limits (``ROM_AM_SVD_THREADS``).
        """
        compute_calibs = True
        if already_computed_calibs is not None:
            compute_calibs = False
            if already_computed_calibs[0] is None:
                compute_calibs = True
        if compute_calibs:
            current_basis = self.reducState.pod.modes
            alg = determine_pod_alg_square_matrices(alg=alg, size_=current_basis.shape[1])
            # Products first, with BLAS's default threads (memory-bound, helped by hyperthreads);
            # only the small r x r decompositions run under the optimized SVD thread limit.
            products = [current_basis.T @ local.pod.modes for local in self.reducStateLocals]

            # ------ [Calibrations] : JAX with JIT --------
            if _parallel._use_batched_svd(alg, products):
                with _parallel._blas_thread_limit():
                    _, calibrations = _parallel._batched_svd_calibrations(np.stack(products), clip_singvals=True)
                self.calibrationQs = list(np.asarray(calibrations))

            # ------ [Calibrations] : plain loop, free-threading or multiprocessing --------
            else:
                results = _parallel._map_small_decompositions(
                    partial(_product_calibration, alg=alg), products, njobs)
                self.calibrationQs = [calib for calib, _ in results]
                _warn_snap_fallback(sum(fell_back for _, fell_back in results))
        else:
            self.calibrationQs=already_computed_calibs
        self.stacked_calib = np.stack(self.calibrationQs)

    def train_regressions(self, kernel, smoothing, degree, epsilon, weights, norm_regr, hidden_layers=np.array([
            40, 40, 40])):

        for i in range(self._p):
            regressor = self._declareRegressor(
                kernel, epsilon, smoothing, degree, norm_regr, hidden_layers)

            input_ = np.vstack(
                (self.reducedControlData[i], self.reducedPrevStateData[i]))
            output_ = self.reducedStateData[i]

            if weights:
                n = input_.shape[1]
                weights_ = self.sigmoid(np.arange(0, n), n)[::-1]
            else:
                weights_ = None

            regressor.train(input_, output_, weights_)

            self.regressor.append(copy.deepcopy(regressor))

    def _declareRegressor(self, kernel, epsilon, smoothing, degree, norm_regr, hidden_layers):
        if self.kernel == "poly":
            regressor = PolynomialDynamicalRegressor(
                smoothing, degree, self.reducState.latent_dim)
        elif self.kernel == "polyC":
            regressor = PolynomialRegressor(
                smoothing, degree, True, norm=norm_regr)
        elif self.kernel == "mlp":
            regressor = SKNNRegressor(
                hidden_layers=hidden_layers, norm=norm_regr)
        elif self.kernel == "lasso":
            regressor = PolynomialLassoRegressor(
                degree, criterion='bic', intercept_=True, norm_regr=norm_regr,
                regul_alpha="auto")
        else:
            regressor = RBFRegressor(
                kernel, epsilon, smoothing, degree, norm=norm_regr)

        return regressor

    def invert_saved_data(self):
        for i in range(self._p):
            self.reducedStateData[i][self.reducStateLocals[i].pod.invertedModes, :] *= -1
            self.reducedPrevStateData[i][self.reducStateLocals[i].pod.invertedModes, :] *= -1

    def initialize_predictions(self, params=None, njobs=1, alg=None):

        if not self._predictedBasis:
            calibs = self.reducState.predictNewModes(params, self.reducStateLocals, njobs=njobs, alg=alg,
                                                    compute_calibration=True,
                                                    aligned_high_accuracy=self.aligned_high_accuracy)
            if self.updateBasis:
                self.cloneBasis = self.reducState.pod.modes.copy()
                # self.L = (self.cloneBasis.T @ prevState) @ (self.cloneBasis.T @ prevState).T

            self._compute_calibrations(njobs = njobs, alg=alg, already_computed_calibs=calibs)

            self._predictedBasis = True

    def predict(self, newControl, newPrevState, controlReduc: RomDimensionalityReducer = None, params=None, takes_low_dimensional_control=False, optimized=True):
        assert (
            controlReduc is not None or self.reducControl is not None), "A control input encoder is not available"

        self.initialize_predictions(params, njobs=self.njobs_online, alg=self.alg_square_matrices)

        if takes_low_dimensional_control:
            coeffControl = newControl
        else:
            if controlReduc is not None:
                coeffControl = controlReduc.encode(newControl, high_dim=False)
            else:
                coeffControl = self.reducControl.encode(newControl, high_dim=False)

        if optimized and newControl.shape[1] == 1:
            new_preds = np.empty(
                (self._p, self.reducState.latent_dim))
            for i in range(self._p):
                xTest = np.vstack(
                    (coeffControl, self.reducStateLocals[i].encode(newPrevState, invertModesAccumulated=True)))
                new_preds[i, :] = self.regressor[i].predict(xTest).ravel()
                new_preds[i, self.reducStateLocals[i].pod.invertedModesAccumulated] *= -1
            new_preds = np.einsum('ijk,ik->ij', self.stacked_calib, new_preds)
            predicted_ = self.reducState.decode(np.dot(new_preds.T, self.reducState.weights).reshape((-1, 1)))
        else:
            new_preds = np.empty(
                (self._p, self.reducState.latent_dim, newControl.shape[1]))
            for i in range(self._p):
                xTest = np.vstack(
                    (coeffControl, self.reducStateLocals[i].encode(newPrevState, invertModesAccumulated=True)))
                new_preds[i, :, :] = self.regressor[i].predict(xTest)
                new_preds[i, self.reducStateLocals[i].pod.invertedModesAccumulated, :] *= -1
            new_preds = np.einsum('ijk,ikl->ijl', self.stacked_calib, new_preds)
            predicted_ = self.reducState.decode(
                np.dot(new_preds.T, self.reducState.weights).T)

        if self.new_regressor is not None:
            omega1, omega2 = self._omega_terms

            xTest = np.vstack(
                (coeffControl, self.reducState.encode(newPrevState)))
            new_predicted_ = self.reducState.decode(
                self.new_regressor.predict(xTest))
            predicted_ *= omega1
            predicted_ += omega2*new_predicted_

        return predicted_

    def save(self, file_name):
        with open(file_name+'.pkl', 'wb') as outp:
            pickle.dump(self, outp, pickle.HIGHEST_PROTOCOL)

    # TODO
    # In next version
    #   @property
    # def state_latent_dim(self):

    #     if self._state_latent_dim is None:
    #         try:
    #             self._state_latent_dim = self.reducState.latent_dim
    #         except AttributeError:
    #             raise AttributeError(
    #                 "The state dimensionality reducer is not yet constructed. The ROM should be trained")
    #     return self._state_latent_dim

    # @property
    # def control_latent_dim(self):

    #     if self._control_latent_dim is None:
    #         try:
    #             self._control_latent_dim = self.reducControl.latent_dim
    #         except AttributeError:
    #             raise AttributeError(
    #                 "The control input dimensionality reducer is not yet constructed. The ROM should be trained")
    #     return self._control_latent_dim
