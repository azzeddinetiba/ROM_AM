"""
Tests for rom_am/static_surrogate.py
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from rom_am.regressors.polynomialLassoRegressor import PolynomialLassoRegressor
from rom_am.regressors.polynomialRegressor import PolynomialRegressor
from rom_am.regressors.skNNRegressor import SKNNRegressor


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
