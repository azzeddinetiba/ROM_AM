import numpy as np
import pytest
from rom_am.edmd import EDMD
from rom_am.rom import ROM

"""
Tests on Extended DMD based on the nonlinear spring example (with unsteady
pressure load) studied in the eDMD_Spring example
"""
input_t = np.load("./tests/DATA/edmd_input_t.npy")
train_t = input_t[:int(0.7*input_t.shape[0])]
input_data = np.load("./tests/DATA/edmd_input_data.npy")
dt = 6e-4

mass = 1000
rigid = 1e7
mu_coeff = 6
mu = mu_coeff * rigid / 0.2
A = 1
pres_init0 = 1e5
Ls0 = 1.2
L0 = 1
pres = 1e6
def p(t): return pres * np.sin(2 * np.pi * 20 * t)


a_ = rigid
b_ = mu
c_ = A * pres_init0
interm = (((np.sqrt((27 * b_ * c_**2 + 4 * a_**3) / b_)) /
           (b_ * 2 * 3**(3. / 2.))) - c_ / (2 * b_))**(1. / 3.)
u0 = interm - a_ / (3 * b_ * interm)

a = -rigid/mass - 3*mu*(u0**2)/mass
b = 3*mu*u0/mass
c = -mu/mass
d1 = (u0**3)*mu/mass + rigid * u0/mass
d2 = A/mass
def d(t): return d1 + d2 * p(t)
def model_param(t): return np.array([a, b, c, d(t), d1, d2])
def v_dot(u, t): return c * u**3 + b * u**2 + a * u + d(t)


correct_model = model_param(0)[[0, 1, 2, 4, 5]]

X = np.load("./tests/DATA/edmd_train_X.npy")
Y = np.load("./tests/DATA/edmd_train_Y.npy")
observables = {"X": [lambda x: x, lambda x: x**2, lambda x: x**3, lambda x: np.ones((1, X.shape[1])), lambda x: p(train_t).reshape((1, -1))],
               "Y": [lambda x: v_dot(x, train_t)]}

edmd = EDMD()
edmd.decompose(X,  Y=Y, dt=dt, observables=observables)


def test_edmd_decomposition():
    assert edmd.modes is not None and edmd.A is not None and np.allclose(
        edmd.A, model_param(0)[[0, 1, 2, 4, 5]])


def test_edmd_prediction():
    pred_t = input_t.copy()
    input_ = np.vstack((input_data[0, :], input_data[0, :]**2, input_data[0, :]
                        ** 3, np.ones((1, len(pred_t))), p(input_t).reshape((1, -1))))
    pred = np.real(edmd.predict(pred_t, x_input=input_))
    correct_sol = v_dot(input_data[0, :], input_t)
    predicted_sol = pred[0, :]
    assert np.allclose(correct_sol, predicted_sol)


@pytest.mark.parametrize("normalization", ["norm", "minmax", "max"])
def test_edmd_rectangular_normalization(normalization):
    rng = np.random.default_rng(42)
    A_true = np.array([
        [10.0, -2.0, 0.5, 0.0, 3.0],
        [0.0, 0.1, 4.0, -1.5, 0.2],
    ])
    X_train = rng.normal(size=(5, 40)) * np.array([[100.0], [1.0], [0.01], [50.0], [10.0]])
    Y_train = A_true @ X_train
    X_test = rng.normal(size=(5, 10)) * np.array([[100.0], [1.0], [0.01], [50.0], [10.0]])
    X_test_copy = X_test.copy()
    Y_test = A_true @ X_test

    rom = ROM(EDMD())
    rom.decompose(X_train.copy(), Y=Y_train.copy(), dt=0.1, normalize=True, normalization=normalization)
    pred = rom.predict(t=0, x_input=X_test)

    assert pred.shape == Y_test.shape
    assert np.array_equal(X_test, X_test_copy)
    assert np.allclose(rom.denormalize(rom.Y), Y_train, rtol=1e-6, atol=1e-6)
    if normalization == "minmax":
        # minmax shifts X and Y independently, so verify roundtrip scaling and predict path
        assert np.allclose(pred, rom.denormalize(rom.model.A @ rom.normalize(X_test)))
    else:
        assert np.allclose(pred, Y_test, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("normalization", ["norm", "minmax", "max"])
def test_edmd_rectangular_normalization_zero_row(normalization):
    rng = np.random.default_rng(7)
    X_train = rng.normal(size=(4, 25))
    X_train[2, :] = 0.0
    Y_train = np.vstack((
        2.0 * X_train[0, :] - X_train[1, :],
        np.zeros(25),
    ))
    X_test = rng.normal(size=(4, 8))
    X_test[2, :] = 0.0
    Y_test = np.vstack((
        2.0 * X_test[0, :] - X_test[1, :],
        np.zeros(8),
    ))

    rom = ROM(EDMD())
    rom.decompose(X_train.copy(), Y=Y_train.copy(), dt=0.1, normalize=True, normalization=normalization)
    pred = rom.predict(t=0, x_input=X_test)

    assert np.allclose(rom.denormalize(rom.Y), Y_train, rtol=1e-6, atol=1e-6)
    assert np.allclose(pred[1, :], 0.0, atol=1e-12)
    if normalization == "minmax":
        assert np.allclose(pred, rom.denormalize(rom.model.A @ rom.normalize(X_test)))
    else:
        assert np.allclose(pred, Y_test, rtol=1e-6, atol=1e-6)
    if normalization == "norm":
        assert np.allclose(rom.denormalize(np.ones((1, 8)), ids=[0]), rom.snap_norms_Y[0])
    elif normalization == "max":
        assert np.allclose(rom.denormalize(np.ones((1, 8)), ids=[0]), rom.snap_max_Y[0, 0])


def test_edmd_square_normalization_keeps_shared_stats():
    rng = np.random.default_rng(1)
    X_train = rng.normal(size=(3, 20))
    Y_train = rng.normal(size=(3, 20))
    rom = ROM(EDMD())
    rom.decompose(X_train.copy(), Y=Y_train.copy(), dt=0.1, normalize=True, normalization="norm")
    assert not hasattr(rom, "snap_norms_Y")
