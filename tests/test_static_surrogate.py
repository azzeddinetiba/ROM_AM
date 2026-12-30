"""
Tests for rom_am/static_surrogate.py
"""

import subprocess
import sys
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from helpers import _make_synthetic_data

from rom_am.regressors.polynomialLassoRegressor import PolynomialLassoRegressor
from rom_am.regressors.polynomialRegressor import PolynomialRegressor
from rom_am.regressors.skNNRegressor import SKNNRegressor
from rom_am.static_surrogate import StaticSurrogate


@pytest.mark.parametrize("make_regressor", [
    lambda: PolynomialRegressor(1e-3, 1),
    lambda: PolynomialLassoRegressor(2),
    lambda: SKNNRegressor(hidden_layers=np.array([5])),
], ids=["ridge", "lasso", "mlp"])
def test_weights_are_optional(make_regressor):
    x = np.random.default_rng(0).standard_normal((2, 40))
    y = np.vstack((x[0] + x[1], x[0] - 2 * x[1]))
    without, with_none = make_regressor(), make_regressor()
    without.train(x, y)
    with_none.train(x, y, None)
    assert_array_equal(without.predict(x), with_none.predict(x))


def _data():
    # Built again for each use: training without copy normalizes the arrays in place
    outputs, prev_outputs, inputs, _ = _make_synthetic_data(seed=300)
    return tuple(map(np.hstack, (inputs, outputs, prev_outputs)))


def _trained(is_dynamical=False, **kwargs):
    inputs, outputs, prev_outputs = _data()
    surrog = StaticSurrogate(is_dynamical=is_dynamical)
    surrog.train(input_data=inputs, output_data=outputs, rank_input=2, rank_output=3, to_copy=[False, False],
                 previous_output_data=prev_outputs if is_dynamical else None, **kwargs)
    return surrog


@pytest.mark.parametrize("is_dynamical", [False, True])
@pytest.mark.parametrize("norm", ["minmax", "l2", "std", "max"])
@pytest.mark.parametrize("reducer", ["POD", "QUAD"])
def test_predict(reducer, norm, is_dynamical):
    surrog = _trained(is_dynamical, outputReduc_model=reducer, regression_model="RBF",
                      norm_regr=[True, True], norm=[norm, norm])
    inputs, _, prev_outputs = _data()
    pred = surrog.predict(new_input=inputs[:, :5], previous_output=prev_outputs[:, :5] if is_dynamical else None)
    assert pred.shape == (30, 5)
    assert np.isfinite(pred).all()


def test_default_regressor():
    pred = _trained().predict(_data()[0][:, :5])
    assert pred.shape == (30, 5)
    assert np.isfinite(pred).all()


def test_stored_inputs():
    surrog = _trained(regression_model="RBF", norm_regr=[True, True])
    inputs = _data()[0]
    surrog.reduce_input(inputs[:, [0]])
    surrog.reduce_input(inputs[:, [1]])
    assert_allclose(surrog.predict_stored_inputs(), surrog.predict(inputs[:, :2]), atol=1e-12)


def test_stored_outputs():
    # With a map, the predictions are restricted to the mapped nodes, and the whole fields come later
    nodes = np.array([0, 4, 7])
    surrog = _trained(regression_model="RBF", outputReduc_model="POD", map_used=nodes)
    whole = _trained(regression_model="RBF", outputReduc_model="POD").predict(_data()[0][:, [0]])
    pred = surrog.predict(_data()[0][:, [0]])
    surrog.store_last_result()
    assert_allclose(pred, whole[nodes], atol=1e-12)
    assert_allclose(surrog.return_big_outputs(), whole, atol=1e-12)


def test_import_without_torch():
    code = """
import builtins
original_import = builtins.__import__
def without_torch(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")
    return original_import(name, *args, **kwargs)
builtins.__import__ = without_torch
from rom_am.static_surrogate import StaticSurrogate
StaticSurrogate()
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
