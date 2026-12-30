"""
Tests for the old surrogate names, kept until December 2027.
To be deleted with rom_am/_deprecated_names.py and the old modules.
"""

import pickle
import warnings
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from helpers import _make_synthetic_data

from rom_am._deprecated_names import _translate
from rom_am.dyn_surrogate import DynSurrogate
from rom_am.fluid_surrogate import FluidSurrog
from rom_am.solid_rom import solid_ROM
from rom_am.static_surrogate import StaticSurrogate
from rom_am.tracked_fluid_surrogate import TrackedFluidSurrog
from rom_am.tracked_param_dyn_surrogate import TrackedParamDynSurrogate

pytestmark = pytest.mark.filterwarnings("ignore:.*December 2027:FutureWarning")


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# ── the same scenario with the old and the new names ─────────────────────────

_REGRESSION = dict(kernel="polyC", degree=1, smoothing=1e-2)


def _data(stacked):
    # train() normalizes its inputs in place: the data is built again for each use
    states, prev_states, controls, params = _make_synthetic_data(seed=300)
    if stacked:
        states, prev_states, controls = map(np.hstack, (states, prev_states, controls))
    return states, prev_states, controls, params


def _run_global(cls, old):
    states, prev_states, controls, _ = _data(stacked=True)
    model = cls(reTrainThres=10)
    if old:
        model.train(dispData=controls, fluidPrevData=prev_states, fluidData=states,
                    rank_pres=3, rank_disp=2, solidReduc=None, precomputedReducLoad=None, **_REGRESSION)
    else:
        model.train(controlData=controls, prevStateData=prev_states, stateData=states,
                    rank_state=3, rank_control=2, controlReduc=None, precomputedReducState=None, **_REGRESSION)
    states, prev_states, controls, _ = _data(stacked=True)
    preds = []
    for i in range(15):
        x, x_prev, u = states[:, [i]], prev_states[:, [i]], controls[:, [i]]
        if old:
            preds.append(model.predict(newDisp=u, newPrevLoad=x_prev, solidReduc=None))
            model.augmentData(newdispData=u, newfluidPrevData=x_prev, newfluidData=x, solidReduc=None)
        else:
            preds.append(model.predict(newControl=u, newPrevState=x_prev, controlReduc=None))
            model.augmentData(newControlData=u, newPrevStateData=x_prev, newStateData=x, controlReduc=None)
    return model, np.hstack(preds)


def _predict(model):
    _, prev_states, controls, _ = _data(stacked=True)
    return model.predict(controls[:, :5], prev_states[:, :5])


_NEW_PARAM = np.array([[0.75]])


def _run_tracked(cls, old):
    """60 online snapshots, with retrainings and two basis updates."""
    states, prev_states, controls, params = _data(stacked=False)
    model = cls(maxLen=500, reTrainThres=10, updateBasis=True, updateThres=25, updateOmega=True)
    common = dict(params=params, multiple_param_regressor=True, cleanup=False, **_REGRESSION)
    if old:
        model.train(dispData=controls, fluidPrevData=prev_states, fluidData=states,
                    rank_pres=3, rank_disp=2, solidReduc=None, **common)
    else:
        model.train(controlData=controls, prevStateData=prev_states, stateData=states,
                    rank_state=3, rank_control=2, controlReduc=None, **common)
    states, prev_states, controls, _ = _data(stacked=True)
    preds = []
    for i in range(60):
        x, x_prev, u = states[:, [i]], prev_states[:, [i]], controls[:, [i]]
        # stepsize: the default step is undefined for snapshots far from the basis, as here
        online = dict(params=_NEW_PARAM, stepsize="complete", current_t=i)
        if old:
            preds.append(model.predict(newDisp=u, newPrevLoad=x_prev, solidReduc=None, params=_NEW_PARAM,
                                       takes_low_dimensional_disp=False))
            model.augmentData(newdispData=u, newfluidPrevData=x_prev, newfluidData=x, solidReduc=None, **online)
        else:
            preds.append(model.predict(newControl=u, newPrevState=x_prev, controlReduc=None, params=_NEW_PARAM,
                                       takes_low_dimensional_control=False))
            model.augmentData(newControlData=u, newPrevStateData=x_prev, newStateData=x, controlReduc=None, **online)
    preds = np.hstack(preds)
    assert len(model.update_instants) == 2
    assert np.isfinite(preds).all()
    return model, preds


def _run_static(cls, old, norm="minmax"):
    """Predictions, then whole fields from the stored inputs and outputs."""
    outputs, _, inputs, _ = _data(stacked=True)
    model = cls()
    common = dict(regression_model="RBF", norm_regr=[True, True], norm=[norm, norm], to_copy=[False, False],
                  map_used=np.array([0, 4, 7]))
    if old:
        model.train(pres_data=inputs, disp_data=outputs, previous_disp_data=None, rank_pres=2, rank_disp=3,
                    forcesReduc_model="POD", dispReduc_model="POD", trained_forcesReduc=False,
                    trained_dispReduc=False, **common)
    else:
        model.train(input_data=inputs, output_data=outputs, previous_output_data=None, rank_input=2, rank_output=3,
                    inputReduc_model="POD", outputReduc_model="POD", trained_inputReduc=False,
                    trained_outputReduc=False, **common)
    u = _data(stacked=True)[2][:, :5]
    if old:
        model.reduce_load(new_load=u)
        pred = model.pred(new_pres=u, previous_disp=None)
        model.store_last_result()
        results = pred, model.return_big_disps(), model.return_big_strains()
    else:
        model.reduce_input(new_input=u)
        pred = model.predict(new_input=u, previous_output=None)
        model.store_last_result()
        results = pred, model.return_big_outputs(), model.predict_stored_inputs()
    return model, np.vstack(results)


def _predict_static(model):
    return model.predict(_data(stacked=True)[2][:, :5])


# old class, new class, scenario, prediction, old attributes set by the scenario
CASES = [
    pytest.param(FluidSurrog, DynSurrogate, _run_global, _predict,
                 ["reducLoad", "reducDisp", "_load_latent_dim", "_disp_latent_dim"], id="FluidSurrog"),
    pytest.param(TrackedFluidSurrog, TrackedParamDynSurrogate, _run_tracked, _predict,
                 ["reducLoad", "reducLoadLocals", "reducDisp", "reducedLoadData", "reducedPrevLoadData",
                  "reducedDispData", "_load_latent_dim", "_disp_latent_dim"], id="TrackedFluidSurrog"),
    pytest.param(solid_ROM, StaticSurrogate, _run_static, _predict_static,
                 ["forcesReduc", "dispReduc_model", "stored_load_coeffs", "stored_disp_coeffs", "current_disp_coeff",
                  "predLoadCoeffs", "predDispCoeffs", "pres_coeff_max", "pres_coeff_min", "pres_coeff_max_min",
                  "disp_coeff_max", "disp_coeff_min", "disp_coeff_max_min"], id="solid_ROM"),
]
old_new = pytest.mark.parametrize("old_cls, new_cls, run, predict, attributes", CASES)


# ── tests ─────────────────────────────────────────────────────────────────────

@old_new
def test_warns_once_at_construction(old_cls, new_cls, run, predict, attributes):
    with pytest.warns(FutureWarning, match=rf"{new_cls.__name__}.*December 2027|December 2027.*{new_cls.__name__}") as record:
        old_cls()
    assert len(record) == 1
    assert record[0].filename == __file__


@old_new
def test_old_keywords_match_new_class(old_cls, new_cls, run, predict, attributes):
    assert_array_equal(run(old_cls, old=True)[1], run(new_cls, old=False)[1])


@old_new
def test_old_attributes_read_and_write(old_cls, new_cls, run, predict, attributes):
    model, _ = run(old_cls, old=True)
    for name in attributes:
        new_name = old_cls._renamed_attributes[name]
        assert getattr(model, name) is getattr(model, new_name)
        replacement = object()
        setattr(model, name, replacement)
        assert getattr(model, new_name) is replacement


@old_new
def test_missing_old_attribute(old_cls, new_cls, run, predict, attributes):
    assert not hasattr(old_cls(), attributes[0])   # not trained yet


@old_new
def test_old_pickle_loads(old_cls, new_cls, run, predict, attributes):
    model, _ = run(old_cls, old=True)
    expected = predict(model)
    old_names = {new: old for old, new in old_cls._renamed_attributes.items()}
    old_state = {old_names.get(name, name): value for name, value in vars(model).items()}
    assert attributes[0] in old_state

    loaded = old_cls.__new__(old_cls)
    with pytest.warns(FutureWarning, match="__class__"):
        loaded.__setstate__(old_state)
    assert not set(vars(loaded)) & set(old_cls._renamed_attributes)
    assert_array_equal(predict(loaded), expected)


@old_new
def test_converted_model_saves_without_warning(old_cls, new_cls, run, predict, attributes):
    model, _ = run(old_cls, old=True)
    expected = predict(model)
    model.__class__ = new_cls
    model.save("model")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with open("model.pkl", "rb") as f:
            loaded = pickle.load(f)
    assert type(loaded) is new_cls
    assert_array_equal(predict(loaded), expected)


def test_old_and_new_names_together_raise():
    with pytest.raises(TypeError, match="solidReduc.*controlReduc"):
        _translate({"solidReduc": None, "controlReduc": None}, FluidSurrog._renamed_arguments)


def test_overridden_update_load_basis_is_called():
    calls = []

    class Custom(TrackedFluidSurrog):
        def _updateLoadBasis(self, solidReduc, current_t=-1):
            old = self.reducLoad.pod.modes.copy()
            super()._updateLoadBasis(solidReduc, current_t)
            calls.append((current_t, np.array_equal(old, self.reducLoad.pod.modes)))

    model, _ = _run_tracked(Custom, old=True)
    assert [t for t, _ in calls] == model.update_instants
    assert len(calls) == 2
    assert not any(unchanged for _, unchanged in calls)


@pytest.mark.parametrize("norm, attributes", [("l2", ["mean", "nrm"]), ("std", ["mean", "std"]), ("max", ["max"])])
def test_old_normalization_attributes(norm, attributes):
    model, _ = _run_static(solid_ROM, old=True, norm=norm)
    for name in attributes:
        assert getattr(model, f"pres_coeff_{name}") is getattr(model, f"input_coeff_{name}")
        assert getattr(model, f"disp_coeff_{name}") is getattr(model, f"output_coeff_{name}")


def test_rank_names_depend_on_the_class():
    dynamical, _ = _run_global(FluidSurrog, old=True)     # rank_pres=3, rank_disp=2
    static, _ = _run_static(solid_ROM, old=True)          # rank_pres=2, rank_disp=3
    assert (dynamical.reducState.latent_dim, dynamical.reducControl.latent_dim) == (3, 2)
    assert (static.inputReduc.latent_dim, static.outputReduc_model.latent_dim) == (2, 3)


def test_tracked_pickle_without_recent_attributes():
    # Models saved by v0.3.x after their training: some attributes did not exist yet
    states, prev_states, controls, params = _data(stacked=False)
    model = TrackedFluidSurrog(maxLen=500, reTrainThres=10, updateBasis=True, updateThres=25)
    model.train(controls, prev_states, states, params=params, rank_pres=3, rank_disp=2,
                multiple_param_regressor=True, **_REGRESSION)
    old_state = dict(vars(model))
    del old_state["aligned_high_accuracy"], old_state["rank_one_update_times"]

    loaded = TrackedFluidSurrog.__new__(TrackedFluidSurrog)
    loaded.__setstate__(old_state)
    loaded.__class__ = TrackedParamDynSurrogate
    states, prev_states, controls, _ = _data(stacked=True)
    for i in range(30):
        x, x_prev, u = states[:, [i]], prev_states[:, [i]], controls[:, [i]]
        assert np.isfinite(loaded.predict(u, x_prev, params=_NEW_PARAM)).all()
        loaded.augmentData(u, x_prev, x, params=_NEW_PARAM, stepsize="complete", computeAngle=True)
    assert len(loaded.update_instants) == 1


def test_subclass_defining_the_new_method_from_the_old_one():
    class Custom(solid_ROM):
        def predict(self, x):
            return self.pred(x)

    model, _ = _run_static(solid_ROM, old=True)
    expected = _predict_static(model)
    model.__class__ = Custom
    assert_array_equal(_predict_static(model), expected)
