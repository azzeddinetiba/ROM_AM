import numpy as np
import collections
from rom_am.regressors.polynomialLassoRegressor import PolynomialLassoRegressor
from rom_am.regressors.polynomialRegressor import PolynomialRegressor
from rom_am.dimreducers.rom_DimensionalityReducer import RomDimensionalityReducer
from rom_am.dimreducers.rom_am.podReducer import PodReducer
from rom_am.dimreducers.rom_am.manifReducer import ManifInterpReducer
from rom_am.regressors.rbfRegressor import RBFRegressor
from rom_am.regressors.polynomialDynamicalRegressor import PolynomialDynamicalRegressor
from warnings import warn
from rom_am.utils import optimization
import pickle
import copy
from scipy.spatial import KDTree
from sklearn.preprocessing import MinMaxScaler
import time
import os


class DynSurrogate:
    r"""Surrogate of a dynamical system, that can be retrained online.

    It predicts the state ``x_k = f(x_{k-1}, u_k)`` from the previous state and the control
    input (the external system), in reduced coordinates. ``train`` reduces the states and the
    control inputs, then fits the regressor f.

    ``train``, ``augmentData`` and ``predict`` take snapshot matrices, one column per snapshot:
    control inputs, previous states and, except in ``predict``, states. The parameters
    (``params``) are optional, see ``TrackedParamDynSurrogate`` for a surrogate dedicated to
    parametric systems. ``input_u`` holds extra inputs, given to the regressor without reduction.

    Parameters
    ----------
    maxLen : int, optional
        Maximum number of snapshots kept for the retrainings; the oldest are dropped.
        Default : 6900
    reTrainThres : int, optional
        A retraining occurs when more than ``reTrainThres`` snapshots were added since the last one.
        Default : 240
    parametric : bool, optional
        aa
        Default : False
    output_folder : str or None, optional
        Folder for the retraining instants and timings (.npy files), relative to the working
        directory. It is created if needed. None gives "coSimData".
        Default : None

    Attributes
    ----------
    trainIn, trainOut : collections.deque
        Reduced inputs and outputs of the regressor, the most recent first.
    reducState, reducControl : RomDimensionalityReducer
        Reducers of the state and of the control input. ``reducControl`` is None if
        ``controlReduc`` was given to ``train``.
    retrain_times : list
        Instants (``current_t`` of ``augmentData``) of the retrainings.

    Notes
    -----
    Specifically, the form of the surrogate is 

    .. math::
        \boldsymbol{x}^{n} = \widehat{F}^n\!\left(\boldsymbol{x}^{n-1},\,  \boldsymbol{u}^{n}\right) = \mathcal{D}\left(\, \mathcal{I}^n\left( \mathcal{E}\left(\boldsymbol{x}^{n-1}\right), \,\,\,  \boldsymbol{u}^{n} \right)\right).

    Examples
    --------
    >>> surrog = DynSurrogate()
    >>> surrog.train(controls, prev_states, states, rank_state=10, kernel="polyC", degree=1)
    >>> prediction = surrog.predict(new_control, new_prev_state)
    >>> surrog.augmentData(new_control, new_prev_state, new_state, current_t=t)
    """

    def __init__(self, maxLen=6900, reTrainThres=240, parametric=False, output_folder=None):
        self.trainIn = collections.deque(maxlen=maxLen)
        self.trainOut = collections.deque(maxlen=maxLen)
        self.maxLen = maxLen
        self.countAugment = 0
        self.reTrainThres = reTrainThres
        self.retrain_count = 0
        self.retrain_times = []
        self.reTrainKernel = None
        self.reTrainSmoothing = None
        self._control_latent_dim = None
        self._state_latent_dim = None
        self.weights = False
        self.param_encoder = None
        self.param_decoder = None
        self.param_regressor = None
        self.multiple_regressor = None
        self.single_regressor = None
        self._p = None
        self._predictedBasis = None
        self.sendSignalBasis = None
        self.retrainingTime = []
        self.retrainingCpuTime = []
        self.output_folder = output_folder
        if self.output_folder is None:
            self.output_folder = 'coSimData'
        os.makedirs("./"+self.output_folder, exist_ok=True)

    def sigmoid(self, x, n=1):
        s = int(n/2)
        a = 0.1*n
        e =  np.exp(-(x-s)/a)
        m = (1. + e)
        return 1/m

    def train(self, controlData, prevStateData, stateData, input_u=None, kernel='thin_plate_spline', smoothing=9.5e-2,
              rank_state=.9999, rank_control=.9999, degree=2, controlReduc: RomDimensionalityReducer = None, epsilon=1.,
              norm=[True, True], center=[True, True], norm_regr="max", params=None, weights=None, param_encoder=False,
              param_decoder=False, param_regressor=False, multiple_param_regressor=False, normalization=["norm", "norm"],
              precomputedReducState=None, alg="svd"):

        self.single_regressor = True
        warning_text = "The data matrix should be of shape (p, N, m) with p the number of parameters"
        if multiple_param_regressor:
            self._p = params.shape[1]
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


        print(" ----- State Reduction -----")
        if precomputedReducState is None:
            if self.param_decoder:
                reducStateLocals = []
                for i in range(len(stateData)):
                    reducStateLocal_ = PodReducer(latent_dim=rank_state)
                    reducStateLocal_.train(stateData[i], normalize=norm[0], normalization=normalization[0],
                                        center=center[0], to_copy=False, alg=alg,)
                    reducStateLocals.append(reducStateLocal_)
                self.reducState = ManifInterpReducer(reducStateLocal_.latent_dim)
                self.reducState.train(reducStateLocals, params)
                self.reducStateLocals = reducStateLocals

            else:
                if isinstance(stateData, list):
                    stateData_ = np.hstack(stateData)
                else:
                    stateData_ = stateData
                self.reducState = PodReducer(latent_dim=rank_state)
                self.reducState.train(stateData_, normalize=norm[0],
                                    center=center[0], to_copy=False, alg="svd",)
        else:
            self.reducState = precomputedReducState

        print(" ----- Control Input Reduction -----")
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

        print(" ----- Regression -----")
        if self.multiple_regressor:
            self.regressor = []
            self.trainIn = []
            self.trainOut = []
            self._k = params.shape[0]
            self.params = params.copy()

            for i in range(self._p):
                if self.param_decoder:
                    usedReducedState = reducStateLocals[i] # Local
                else:
                    usedReducedState = self.reducState # Global
                trainIn = collections.deque(maxlen=self.maxLen)
                trainOut = collections.deque(maxlen=self.maxLen)
                input_ = np.vstack((reducControl.encode(controlData[i], high_dim=False),
                                usedReducedState.encode(prevStateData[i])))
                if kernel == "poly":
                    regressor = PolynomialDynamicalRegressor(
                        smoothing, degree, usedReducedState.latent_dim)
                elif kernel == "polyC":
                    regressor = PolynomialRegressor(smoothing, degree, True, norm = norm_regr)
                else:
                    regressor = RBFRegressor(kernel, epsilon, smoothing, degree, norm = norm_regr)
                regressor.train(input_, usedReducedState.encode(stateData[i]), weights)
                self.regressor.append(copy.deepcopy(regressor))
                # Store for later updates
                for j in range(input_.shape[1]):
                    trainIn.appendleft(input_[:, [j]])
                    trainOut.appendleft(usedReducedState.encode(stateData[i])[:, j])
                self.trainIn.append(copy.deepcopy(trainIn))
                self.trainOut.append(copy.deepcopy(trainOut))


            scaleTree = MinMaxScaler()
            scaleTree.fit(params.T)
            self.scaleTree = scaleTree
            self.param_tree = KDTree(scaleTree.transform(params.T))



        if self.single_regressor:
            if params is not None:
                self.param_regressor = True

            input_ = np.vstack((reducControl.encode(controlData, high_dim=False),
                            self.reducState.encode(prevStateData)))
            if self.param_regressor:
                input_ = np.vstack((input_, params))
            if input_u is not None:
                input_ = np.vstack((input_, input_u))

            # Store for later updates
            self.trainIn = collections.deque(input_.T, maxlen=self.maxLen)
            # We add this to keep the solutions conformal with the previous version, where a for loop was used to append to the deque
            self.trainIn = collections.deque(
                np.flip(np.column_stack(self.trainIn), axis=1).T, maxlen=self.maxLen)

            self.trainOut = collections.deque(self.reducState.reduced_data.T, maxlen=self.maxLen)
            # We add this to keep the solutions conformal with the previous version, where a for loop was used to append to the deque
            self.trainOut = collections.deque(
                np.flip(np.column_stack(self.trainOut), axis=1).T, maxlen=self.maxLen)
            # for i in range(input_.shape[1]):
            #     self.trainIn.appendleft(input_[:, [i]])
            #     self.trainOut.appendleft(self.reducState.reduced_data[:, [i]])

            if kernel == "poly":
                self.regressor = PolynomialDynamicalRegressor(
                    smoothing, degree, self.reducState.latent_dim)
            elif kernel == "lasso":
                self.regressor = PolynomialLassoRegressor(poly_degree=degree, criterion='bic', norm_regr=norm_regr)
            elif kernel == "polyC":
                self.regressor = PolynomialRegressor(smoothing, degree, True, norm = norm_regr)
            else:
                self.regressor = RBFRegressor(kernel, epsilon, smoothing, degree, norm = norm_regr)
            self.regressor.train(input_, self.reducState.reduced_data, weights)

    def augmentData(self, newControlData, newPrevStateData, newStateData, current_t=-1, params = None, controlReduc: RomDimensionalityReducer = None, changeTheBasis=None):
        assert (
            controlReduc is not None or self.reducControl is not None), "A control input encoder is not available"
        if controlReduc is not None:
            controlCoeff = controlReduc.encode(newControlData, high_dim=False)
        else:
            controlCoeff = self.reducControl.encode(newControlData, high_dim=False)
        prevStateCoeff = self.reducState.encode(newPrevStateData)
        outStateCoeff = self.reducState.encode(newStateData)
        input_ = np.vstack((controlCoeff, prevStateCoeff))
        if params is not None:
            input_ = np.vstack((input_, params))

        self.trainIn.appendleft(input_.ravel())
        self.trainOut.appendleft(outStateCoeff.ravel())

        if changeTheBasis is not None and controlReduc is not None:

            tmpIn = np.column_stack(self.trainIn)
            tmpIn[:controlReduc.latent_dim, :] = changeTheBasis @ tmpIn[:controlReduc.latent_dim, :]
            self.trainIn = collections.deque(tmpIn.T, maxlen = self.maxLen)
            # for i in range(1, len(self.trainIn)):
            #     self.trainIn[i] = np.vstack((changeTheBasis @ self.trainIn[i][:controlReduc.latent_dim, [
            #                                 0]], self.trainIn[i][controlReduc.latent_dim:, [0]]))
            self.countAugment = self.reTrainThres

        self.countAugment += 1
        if self.countAugment > self.reTrainThres:
            self._reTrain(self.weights)
            self.retrain_count += 1
            self.retrain_times.append(current_t)
            self.countAugment = 0
            with open(self.output_folder+"/retraining_instants.npy", 'wb') as f:
                np.save(f, np.array(self.retrain_times))

    def _reTrain(self, weights=True):
        print("=== - Retraining the Interpolator - ===")

        t0 = time.time()
        t0c = time.process_time()
        if weights:
            n = len(self.trainIn)
            weights = self.sigmoid(np.arange(0, n), n)[::-1]
        else:
            weights = None
        self.regressor.train(np.column_stack(self.trainIn), np.column_stack(self.trainOut), weights=weights)
        t1c = time.process_time()
        t1 = time.time()
        self.retrainingTime.append(t1 - t0)
        with open(self.output_folder+"/retraining_time.npy", 'wb') as f:
            np.save(f, np.array(self.retrainingTime))
        self.retrainingCpuTime.append(t1c - t0c)
        with open(self.output_folder+"/retraining_CPUtime.npy", 'wb') as f:
            np.save(f, np.array(self.retrainingCpuTime))

    def predict(self, newControl, newPrevState, input_u=None, controlReduc: RomDimensionalityReducer = None, params=None, k=None, nnls_tikhonov=None, predict_low_dimensional=False):
        assert (
            controlReduc is not None or self.reducControl is not None), "A control input encoder is not available"
        if self.param_decoder:
            if self._predictedBasis is None:
                if not self._predictedBasis:
                    self.reducState.predictNewModes(params, self.reducStateLocals)

        if controlReduc is not None:
            coeffControl = controlReduc.encode(newControl, high_dim=False)
        else:
            coeffControl = self.reducControl.encode(newControl, high_dim=False)
        if not (self.param_decoder and self.multiple_regressor):
            xTest = np.vstack((coeffControl, self.reducState.encode(newPrevState)))

        if not self.multiple_regressor:
            if params is not None:
                xTest = np.vstack((xTest, params))

            if input_u is not None:
                xTest = np.vstack((xTest, input_u))

            stateReconsCoeff = self.regressor.predict(xTest)
            if predict_low_dimensional:
                predicted_ = stateReconsCoeff
            else:
                predicted_ = self.reducState.decode(stateReconsCoeff)
        else:
            if k is None:
                k = self._k + 1
            _, closestParamsIds = self.param_tree.query(
                (self.scaleTree.transform(params.T).T).ravel(), k=k)
            new_preds = np.empty(
                (k, self.reducState.latent_dim, newControl.shape[1]))
            for i in range(len(closestParamsIds)):
                if self.param_decoder:
                    xTest = np.vstack(
                        (coeffControl, self.reducStateLocals[i].encode(newPrevState, invertModes=True)))
                new_preds[i, :, :] = self.regressor[closestParamsIds[i]].predict(
                    xTest)
                if self.param_decoder:
                    new_preds[i, self.reducStateLocals[i].pod.invertedModes, :] = - \
                        new_preds[i, self.reducStateLocals[i].pod.invertedModes, :]
                    new_preds = self.reducState.calibrationQ @ new_preds
            weights = optimization.cnvx_nnls(self.scaleTree.transform(params.T).T,
                                      self.scaleTree.transform(self.params[:, closestParamsIds].T).T, mu=nnls_tikhonov)

            predicted_ = self.reducState.decode(np.dot(new_preds.T, weights).T)

        return predicted_

    def save(self, file_name):
        with open(file_name+'.pkl', 'wb') as outp:
            pickle.dump(self, outp, pickle.HIGHEST_PROTOCOL)

    #TODO
    #In next version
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
