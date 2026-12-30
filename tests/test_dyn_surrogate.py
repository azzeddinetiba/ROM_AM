"""
Tests for rom_am/dyn_surrogate.py
"""

import warnings
import numpy as np
import pytest
from helpers import _make_synthetic_data

from rom_am.dimreducers.rom_am.podReducer import PodReducer
from rom_am.dyn_surrogate import DynSurrogate


def _stacked_data(seed=300):
    """States, previous states and controls of all the parameters, side by side."""
    states, prev_states, controls, params = _make_synthetic_data(seed=seed)
    n_samples = states[0].shape[1]
    return (np.hstack(states), np.hstack(prev_states), np.hstack(controls),
            np.repeat(params, n_samples, axis=1))


def _trained(reTrainThres=240, **kwargs):
    # train() normalizes its inputs in place: the data is built again for each model
    states, prev_states, controls, _ = _stacked_data()
    surrog = DynSurrogate(reTrainThres=reTrainThres)
    surrog.train(controlData=controls, prevStateData=prev_states, stateData=states,
                 kernel="polyC", degree=1, smoothing=1e-2, rank_state=3, rank_control=2, **kwargs)
    return surrog


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("n_snapshots", [1, 5])
def test_predict_shape_and_finite(n_snapshots):
    _, prev_states, controls, _ = _stacked_data()
    pred = _trained().predict(controls[:, :n_snapshots], prev_states[:, :n_snapshots])
    assert pred.shape == (30, n_snapshots)
    assert np.isfinite(pred).all()


def test_params_as_regressor_input():
    _, prev_states, controls, params = _stacked_data()
    surrog = _trained(params=params)
    preds = [surrog.predict(controls[:, [0]], prev_states[:, [0]], params=np.array([[mu]]))
             for mu in (0.75, 1.25)]
    assert np.isfinite(preds).all()
    assert not np.allclose(*preds)


def test_augment_retrains_at_threshold():
    states, prev_states, controls, _ = _stacked_data()
    surrog = _trained(reTrainThres=3)
    for i in range(4):
        surrog.augmentData(newControlData=controls[:, [i]], newPrevStateData=prev_states[:, [i]],
                           newStateData=states[:, [i]])
    assert surrog.retrain_count == 1
    assert surrog.countAugment == 0


def test_external_control_reducer():
    states, prev_states, controls, _ = _stacked_data()
    reducer = PodReducer(latent_dim=2)
    reducer.train(controls.copy(), normalize=True, center=True, alg="svd")
    surrog = _trained(controlReduc=reducer)
    assert surrog.reducControl is None
    surrog.augmentData(controls[:, [0]], prev_states[:, [0]], states[:, [0]], controlReduc=reducer)
    pred = surrog.predict(controls[:, [0]], prev_states[:, [0]], controlReduc=reducer)
    assert np.isfinite(pred).all()


def test_no_deprecation_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _trained()
