import numpy as np
import time
from rom_am.regressors.polynomialLassoRegressor import PolynomialLassoRegressor
from rom_am.regressors.polynomialLassoDynamicalRegressor import PolynomialLassoDynamicalRegressor
from rom_am.regressors.dynamicalRbfRegressor import DynamicalRBFRegressor
from rom_am.regressors.polynomialRegressor import PolynomialRegressor
from rom_am.regressors.rbfRegressor import RBFRegressor
from rom_am.dimreducers.rom_am.podReducer import PodReducer
from rom_am.dimreducers.rom_am.quadManReducer import QuadManReducer
import pickle
import warnings


class StaticSurrogate:
    """Surrogate of a static relation between an input and an output field.

    It predicts the output ``y = f(u)`` using an Encoder-Regressor-Decoder approach: 
    ``train`` reduces the inputs and the outputs, then fits the regressor f.

    Parameters
    ----------
    is_dynamical : bool, optional
        If True, the regressor also takes the previous output: ``previous_output_data`` is then
        required in ``train``, and ``previous_output`` in ``predict``. See also ``DynSurrogate``.
        Default : False
    alpha : float, optional
        aa
        Default : .5

    Attributes
    ----------
    inputReduc, outputReduc_model : RomDimensionalityReducer
        Reducers of the inputs and of the outputs.
    regressor : RomRegressor
        The regressor between the reduced inputs and outputs.

    Examples
    --------
    >>> surrog = StaticSurrogate()
    >>> surrog.train(inputs, outputs, rank_input=10, rank_output=10, regression_model="RBF",
    ...              to_copy=[False, False])
    >>> prediction = surrog.predict(new_input)
    """

    def __init__(self, is_dynamical=False, alpha=.5):
        self.encoding_time = np.array([])
        self.regression_time = np.array([])
        self.decoding_time = np.array([])
        self.map_used = None
        self.inverse_project_mat = None
        self.stored_output_coeffs = []
        self.stored_input_coeffs = []
        self.norm_regr = False
        self.current_output_coeff = None
        self.torch_model = None
        if is_dynamical:
            self.is_dynamical = True
        else:
            self.is_dynamical = False
        self.previousRes = None
        self.alpha = alpha
        self.predInputCoeffs = []
        self.predOutputCoeffs = []

    def train(self,
              input_data,
              output_data,
              rank_output=None,
              rank_input=None,
              ids=None,
              map_used=None,
              regression_model=None,
              inputReduc_model=None,
              outputReduc_model=None,
              norm_regr=[False, False],
              norm_dimRed=[True, True],
              center_dimRed=[True, True],
              norm=["l2", "l2"],
              algs=["svd", "svd"],
              to_copy=[True, True],
              to_copy_order=['F', 'F'],
              remove_outliers=False,
              previous_output_data=None,
              trained_inputReduc=False,
              trained_outputReduc=False,
              nn_file_name=None,
              nn_layers=[40, 40, 20, 20, 4],
              nn_activations=["Sigmoid", "Sigmoid", "Sigmoid", "Sigmoid", ""]
              ):
        """Training the surrogate

        Parameters
        ----------
        input_data  : numpy.ndarray
            Snapshot matrix of the inputs, of (Nin, m) size
        output_data  : numpy.ndarray
            Snapshot matrix of the outputs, of (Nout, m) size
        rank_output  : int, double or None
            The latent dimension for the output field.
            If outputReduc_model is a an instance of a custom class, rank_output
            is ignored. If outputReduc_model is chosen among `dimreducers`
            implemented classes, it is chosen as the latent dimension.
            If None, no reduction is used on the POD.
            Default : None
        rank_input  : int, double or None
            The latent dimension for the input field.
            If inputReduc_model is a an instance of a custom class,
            `rank_input` is ignored. If inputReduc_model is chosen
            among `dimreducers` implemented classes, it is chosen as
            the latent dimension.
            If None, no reduction is used on the POD.
            Default : None
        ids        : numpy.ndarray, optional
            Array of indices corresponding to the data points used for the
            dimensionality reduction. If None, all the data is used.
            Default : None
        map_used   : numpy.ndarray or None
            Snapshot matrix of mapping indices (from interface
            nodes to all the nodes), of (N, n) size.
            If None, no mapping is used
            Default : None
        regression_model   : str, RomRegressor or None
            An instance of the RomRegressor class for the regression.
            If None or "PolyLasso", PolynomialLassoRegressor is used.
            If "PolyRidge" PolynomialRegressor is used.
            If "RBF" RBFRegressor is used.
            Default : None
        inputReduc_model   : str, RomDimensionalityReducer or None
            An instance of the RomDimensionalityReducer class for the input encoder.
            If None or "POD", PodReducer is used.
            Default : None
        outputReduc_model   : str, RomDimensionalityReducer or None
            An instance of the RomDimensionalityReducer class for the output decoder.
            If None or "QUAD", QuadManReducer is used.
            If "POD", PodReducer is used
            Default : None
        norm_regr  : list of 2 booleans, optional
            Whether to normalize the inputs and outputs of the regression
            model. The normalization used is chosen by the `norm`argument
            Default : [True, True]
        norm_dimRed  : list of 2 booleans, optional
            Default : [True, True]
        center_dimRed  : list of 2 booleans, optional
            Default : [True, True]
        norm       : list of 2 strs, optional
            Type of normalization used ([inputs, outputs]).
            "minmax" for min-max normalization. "l2" for L2
            normalization. "std" for standardization.
            Default : ["minmax", "minmax"]
        algs       : list of 2 strs, optional
            Type of decomposition used ([inputs, outputs]).
            Whether to use the SVD on decomposition ("svd") or
            the eigenvalue problem on snaphot matrices ("snap")
            Default : ["svd", "svd"]
        to_copy  : list of 2 booleans, optional
            Default : [True, True]
        to_copy_order  : list of 2 booleans, optional
            Default : [True, True]

        Returns
        ------

        """

        if to_copy[0] or to_copy[1]:
            warnings.warn("`to_copy` parameter will be removed "
                        "Copying the snapshots informations will be avoided for memory savings"
                        "To use the future default and silence this warning "
                        "we advise to pass `to_copy=[False, False]`. ",
                        FutureWarning, stacklevel=1)

        # ========= Separation of converged iterations and subiterations ==================
        unused_output_data = None
        m = output_data.shape[1]
        self.map_used = map_used
        assert (m == input_data.shape[1])
        if ids is None:
            used_output_data = output_data
            used_input_data = input_data

        else:
            used_output_data = output_data[:, ids]
            unused_output_data = output_data[:,
                                         np.setdiff1d(np.arange(0, m, 1), ids)]
            used_input_data = input_data[:, ids]
            unused_input_data = input_data[:,
                                         np.setdiff1d(np.arange(0, m, 1), ids)]

        # ========= Reduction of the output data ==================
        if outputReduc_model == "POD":
            self.outputReduc_model = PodReducer(latent_dim=rank_output)
        elif outputReduc_model is None or outputReduc_model == "QUAD":
            self.outputReduc_model = QuadManReducer(
                latent_dim=rank_output)
        else:
            self.outputReduc_model = outputReduc_model

        if not trained_outputReduc:
            self.outputReduc_model.train(used_output_data, map_used=map_used,
                                       alg=algs[1], to_copy=to_copy[1], center=center_dimRed[1], normalize=norm_dimRed[1], to_copy_order=to_copy_order[1])
        output_coeff = self.outputReduc_model.reduced_data

        if self.is_dynamical:
            previous_output_coeff = self.outputReduc_model.encode(
                previous_output_data)
        else:
            previous_output_coeff = None

        # ========= Reduction of the input data ==================
        if inputReduc_model is None or inputReduc_model == "POD":
            self.inputReduc = PodReducer(latent_dim=rank_input)
        elif inputReduc_model == "QUAD":
            self.inputReduc = QuadManReducer(latent_dim=rank_input)
        else:
            self.inputReduc = inputReduc_model

        if not trained_inputReduc:
            self.inputReduc.train(used_input_data, alg=algs[0], to_copy=to_copy[0],
                                   normalize=norm_dimRed[0], center=center_dimRed[0], to_copy_order=to_copy_order[0])
        input_coeff = self.inputReduc.reduced_data

        if ids is not None:

            self.inputReduc.check_encoder_in(unused_input_data)
            unus_input_coeff = self.inputReduc.encode(
                unused_input_data)
            self.inputReduc.check_encoder_out(unus_input_coeff)
            self.outputReduc_model.check_encoder_in(unused_output_data)
            unus_output_coeff = self.outputReduc_model.encode(
                unused_output_data)
            self.outputReduc_model.check_encoder_out(unus_output_coeff)

        self.norm_regr = [False, False]
        self.norms = norm
        if norm_regr[1]:
            if norm[1] == "minmax":
                output_coeff_max = np.max(output_coeff, axis=1)[:, np.newaxis]
                output_coeff_min = np.min(output_coeff, axis=1)[:, np.newaxis]
                output_coeff_max_min = np.where(np.isclose(
                    output_coeff_max - output_coeff_min, 0), 1, output_coeff_max - output_coeff_min)

                output_coeff = (output_coeff - output_coeff_min) / \
                    (output_coeff_max_min)
                if self.is_dynamical:
                    previous_output_coeff = (previous_output_coeff - output_coeff_min) / \
                        (output_coeff_max_min)

                self.output_coeff_max = output_coeff_max
                self.output_coeff_min = output_coeff_min
                self.output_coeff_max_min = output_coeff_max_min
            elif norm[1] == "l2":
                output_coeff_mean = np.mean(output_coeff, axis=1)[:, np.newaxis]
                output_coeff_nrm = np.linalg.norm(
                    output_coeff, axis=1)[:, np.newaxis]

                output_coeff = (output_coeff - output_coeff_mean) / \
                    (output_coeff_nrm)
                if self.is_dynamical:
                    previous_output_coeff = (previous_output_coeff - output_coeff_mean) / \
                        (output_coeff_nrm)

                self.output_coeff_mean = output_coeff_mean
                self.output_coeff_nrm = output_coeff_nrm
            elif norm[1] == "std":
                output_coeff_mean = np.mean(output_coeff, axis=1)[:, np.newaxis]
                output_coeff_std = np.std(output_coeff, axis=1)[:, np.newaxis]

                output_coeff = (output_coeff - output_coeff_mean) / \
                    (output_coeff_std)
                if self.is_dynamical:
                    previous_output_coeff = (previous_output_coeff - output_coeff_mean) / \
                        (output_coeff_std)

                self.output_coeff_mean = output_coeff_mean
                self.output_coeff_std = output_coeff_std
            elif norm[1] == "max":
                output_coeff_max = np.max(np.abs(output_coeff), axis=1)[
                    :, np.newaxis]
                output_coeff = (output_coeff) / (output_coeff_max)
                if self.is_dynamical:
                    previous_output_coeff = (
                        previous_output_coeff) / (output_coeff_max)
                self.output_coeff_max = output_coeff_max

            self.norm_regr[1] = True

        if norm_regr[0]:
            if norm[0] == "minmax":
                input_coeff_max = np.max(input_coeff, axis=1)[:, np.newaxis]
                input_coeff_min = np.min(input_coeff, axis=1)[:, np.newaxis]
                input_coeff_max_min = np.where(np.isclose(
                    input_coeff_max - input_coeff_min, 0), 1, input_coeff_max - input_coeff_min)

                input_coeff = (input_coeff - input_coeff_min) / \
                    (input_coeff_max_min)

                self.input_coeff_max = input_coeff_max
                self.input_coeff_min = input_coeff_min
                self.input_coeff_max_min = input_coeff_max_min
            elif norm[0] == "l2":
                input_coeff_mean = np.mean(input_coeff, axis=1)[:, np.newaxis]
                input_coeff_nrm = np.linalg.norm(
                    input_coeff, axis=1)[:, np.newaxis]

                input_coeff = (input_coeff - input_coeff_mean) / (input_coeff_nrm)

                self.input_coeff_nrm = input_coeff_nrm
                self.input_coeff_mean = input_coeff_mean
            elif norm[0] == "std":
                input_coeff_mean = np.mean(input_coeff, axis=1)[:, np.newaxis]
                input_coeff_std = np.std(input_coeff, axis=1)[:, np.newaxis]

                input_coeff = (input_coeff - input_coeff_mean) / (input_coeff_std)

                self.input_coeff_std = input_coeff_std
                self.input_coeff_mean = input_coeff_mean
            elif norm[0] == "max":
                input_coeff_max = np.max(np.abs(input_coeff), axis=1)[
                    :, np.newaxis]
                input_coeff = (input_coeff) / (input_coeff_max)
                self.input_coeff_max = input_coeff_max

            self.norm_regr[0] = True

            if ids is not None:
                unus_output_coeff = (unus_output_coeff - output_coeff_min) / \
                    (output_coeff_max_min)
                unus_input_coeff = (unus_input_coeff -
                                   input_coeff_min) / (input_coeff_max_min)

        # ========= Regression =========
        if ids is None:
            input_coeff_tr = input_coeff
            output_coeff_tr = output_coeff
        else:
            input_coeff_tr = np.hstack((unus_input_coeff, input_coeff))
            output_coeff_tr = np.hstack(
                (unus_output_coeff, output_coeff))

        # Removing outliers
        if remove_outliers:
            input_coeff_tr, ids_tr = self.reject_outliers(input_coeff_tr)
            output_coeff_tr = output_coeff_tr[:, ids_tr]
            if self.is_dynamical:
                previous_output_coeff = previous_output_coeff[:, ids_tr]

        if not self.is_dynamical:
            if regression_model is None or regression_model == "PolyLasso":
                self.regressor = PolynomialLassoRegressor(
                    poly_degree=2, criterion='bic')
            elif regression_model == "PolyRidge":
                self.regressor = PolynomialRegressor()
            elif regression_model == "RBF":
                self.regressor = RBFRegressor()
            elif regression_model == "NN":
                # Imported here, as it requires PyTorch, which is optional
                from rom_am.regressors.nnRegressor import NNRegressor
                self.regressor = NNRegressor(
                    file_name=nn_file_name, nn_layers=nn_layers, nn_activations=nn_activations)
            else:
                self.regressor = regression_model
        else:
            if regression_model is None or regression_model == "PolyDynamicalLasso":
                self.regressor = PolynomialLassoDynamicalRegressor(
                    poly_degree=2, criterion='bic')
            elif regression_model == "RBF":
                self.regressor = DynamicalRBFRegressor()
            else:
                self.regressor = regression_model

        if not self.is_dynamical:
            self.regressor.train(input_coeff_tr, output_coeff_tr)
        else:
            self.regressor.train(
                input_coeff_tr, output_coeff_tr, previous_output_coeff)

    def reject_outliers(self, data, m=8):
        ids_ = np.max((np.abs(data - np.mean(data, axis=1).reshape((-1, 1)))),
                      axis=0) < m*np.std(data, axis=0)
        return data[:, ids_], ids_

    def predict(self, new_input, previous_output=None, alpha=None):
        """Prediction of the outputs

        Parameters
        ----------
        new_input  : numpy.ndarray
            Snapshot matrix of input data, of (Nin, m) size

        Returns
        ------
        output_result : numpy.ndarray
            Solution matrix data, of (Nout, m) size

        """
        t0 = time.time()
        self.inputReduc.check_encoder_in(new_input)
        pred_input_coeff = self.inputReduc.encode(new_input)
        if pred_input_coeff is None:
            return None
        else:
            self.inputReduc.check_encoder_out(pred_input_coeff)
        t1 = time.time()

        if self.norm_regr[0]:
            if self.norms[0] == "minmax":
                pred_input_coeff = (pred_input_coeff -
                                   self.input_coeff_min) / self.input_coeff_max_min
            elif self.norms[0] == "l2":
                pred_input_coeff = (pred_input_coeff -
                                   self.input_coeff_mean) / self.input_coeff_nrm
            elif self.norms[0] == "std":
                pred_input_coeff = (pred_input_coeff -
                                   self.input_coeff_mean) / self.input_coeff_std
            elif self.norms[0] == "max":
                pred_input_coeff = (pred_input_coeff) / self.input_coeff_max

        if self.is_dynamical:
            self.outputReduc_model.check_encoder_in(previous_output)
            previous_output_coeff = self.outputReduc_model.encode(previous_output)
            self.outputReduc_model.check_encoder_out(previous_output_coeff)
            if self.norm_regr[1]:
                if self.norms[1] == "minmax":
                    previous_output_coeff = (previous_output_coeff -
                                           self.output_coeff_min) / self.output_coeff_max_min
                elif self.norms[1] == "l2":
                    previous_output_coeff = (previous_output_coeff -
                                           self.output_coeff_mean) / self.output_coeff_nrm
                elif self.norms[1] == "std":
                    previous_output_coeff = (previous_output_coeff -
                                           self.output_coeff_mean) / self.output_coeff_std
                elif self.norms[1] == "max":
                    previous_output_coeff = (
                        previous_output_coeff) / self.output_coeff_max

        # ============== Regression predicts =====================
        t2 = time.time()
        self.regressor.check_predict_in(pred_input_coeff)
        if not self.is_dynamical:
            res1 = self.regressor.predict(pred_input_coeff)
        else:
            res1 = self.regressor.predict(
                pred_input_coeff, previous_output_coeff, alpha=alpha)
        self.regressor.check_predict_out(res1)
        # self.predInputCoeffs.append(pred_input_coeff)
        # np.save("./coSimData/predInputCoeffs.npy", np.hstack(self.predInputCoeffs))
        # self.predOutputCoeffs.append(res1)
        # np.save("./coSimData/predOutputCoeffs.npy", np.hstack(self.predOutputCoeffs))
        # if self.previousRes is not None:
        #     if alpha is None:
        #         alpha = self.alpha
        #     print("\n -- RELAXINGG - - \n")
        #     res1 = alpha * res1 + (1-alpha) * self.previousRes
        # self.previousRes = res1.copy()
        t3 = time.time()

        # ============== Check if new point is close to seen data =====================
        # self.outputReduc_model._check_encode_nearness(res1)
        # res1 = self.outputReduc_model.correct_far_point(res1)

        # ============== Denormalize output coefficients =====================
        if self.norm_regr[1]:
            if self.norms[1] == "minmax":
                res1 = (res1 * self.output_coeff_max_min) + self.output_coeff_min
            elif self.norms[1] == "l2":
                res1 = (res1 * self.output_coeff_nrm) + self.output_coeff_mean
            elif self.norms[1] == "std":
                res1 = (res1 * self.output_coeff_std) + self.output_coeff_mean
            elif self.norms[1] == "max":
                res1 = (res1 * self.output_coeff_max)

        t4 = time.time()
        self.outputReduc_model.check_decoder_in(res1)
        res = self.outputReduc_model.decode(res1)
        self.outputReduc_model.check_decoder_out(res)
        if self.map_used is not None:
            self.current_output_coeff = res1.copy()
        t5 = time.time()

        # ============== Saving some profiling information =====================
        if len(self.encoding_time) < 21:
            self.encoding_time = np.append(self.encoding_time, t1-t0)
            self.regression_time = np.append(self.regression_time, t3-t2)
            self.decoding_time = np.append(
                self.decoding_time, t5-t4)

        return res

    def save_times(self, files_names):

        if len(self.encoding_time) < 21:
            time_arrays = [self.encoding_time, self.regression_time,
                           self.decoding_time,]
            for i in range(3):
                np.save(files_names[i], time_arrays[i])
        else:
            pass

    def store_last_result(self):

        if self.current_output_coeff is not None:
            self.stored_output_coeffs.append(self.current_output_coeff.copy())

    def return_big_outputs(self):
        return self.outputReduc_model.decode(np.hstack(self.stored_output_coeffs), high_dim=True)

    def reduce_input(self, new_input):
        pred_input_coeff = self.inputReduc.encode(new_input)
        if self.norm_regr[0]:
            if self.norms[0] == "minmax":
                pred_input_coeff = (pred_input_coeff -
                                   self.input_coeff_min) / self.input_coeff_max_min
            elif self.norms[0] == "l2":
                pred_input_coeff = (pred_input_coeff -
                                   self.input_coeff_mean) / self.input_coeff_nrm
            elif self.norms[0] == "std":
                pred_input_coeff = (pred_input_coeff -
                                   self.input_coeff_mean) / self.input_coeff_std
            elif self.norms[0] == "max":
                pred_input_coeff = (pred_input_coeff) / self.input_coeff_max
        self.stored_input_coeffs.append(pred_input_coeff.copy())

    def predict_stored_inputs(self):
        res1 = self.regressor.predict(np.hstack(self.stored_input_coeffs))
        if self.norm_regr[1]:
            if self.norms[1] == "minmax":
                res1 = (res1 * self.output_coeff_max_min) + self.output_coeff_min
            elif self.norms[1] == "l2":
                res1 = (res1 * self.output_coeff_nrm) + self.output_coeff_mean
            elif self.norms[1] == "std":
                res1 = (res1 * self.output_coeff_std) + self.output_coeff_mean
            elif self.norms[1] == "max":
                res1 = res1 * self.output_coeff_max
        return self.outputReduc_model.decode(res1)

    def save(self, file_name):
        with open(file_name+'.pkl', 'wb') as outp:
            pickle.dump(self, outp, pickle.HIGHEST_PROTOCOL)

    def loadNNmodel(self, file_name):
        self.regressor.loadNNmodel(file_name)
