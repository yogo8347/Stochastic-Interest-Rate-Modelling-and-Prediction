import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cir  # noqa: E402


def test_short_maturity_yield_equals_the_short_rate():
    y = cir.cir_yield_curve(np.array([0.03, 0.05]), np.array([1e-6]), 0.5, 0.04, 0.1)
    assert np.allclose(y[:, 0], [0.03, 0.05], atol=1e-6)


def test_long_maturity_yield_converges_to_the_closed_form_limit():
    """As tau grows the yield tends to 2*kappa*theta/(gamma+kappa), at rate 1/tau (so check convergence, not equality)."""
    k, th, sg = 0.3, 0.05, 0.1
    limit = 2 * k * th / (np.sqrt(k**2 + 2 * sg**2) + k)
    err = [abs(cir.cir_yield_curve(np.array([0.05]), np.array([t]), k, th, sg)[0, 0] - limit) for t in (25.0, 100.0, 400.0)]
    assert err[0] > err[1] > err[2]                                      # strictly approaching the limit
    assert err[2] < 0.02 * limit


def test_bond_prices_are_valid_and_decreasing_in_the_short_rate():
    taus = np.array([0.5, 1, 2, 5])
    y = cir.cir_yield_curve(np.array([0.01, 0.03, 0.08]), taus, 0.4, 0.05, 0.12)
    price = np.exp(-y * taus)
    assert ((price > 0) & (price < 1)).all()
    assert (np.diff(price, axis=0) < 0).all()                            # higher short rate -> lower bond price


def test_calibration_recovers_a_curve_generated_by_the_model():
    true = (0.4, 0.05, 0.12)
    rng = np.random.default_rng(0)
    r0 = rng.uniform(0.01, 0.07, 400)
    Y = cir.cir_yield_curve(r0, cir.MATS, *true)
    fit = cir.calibrate(r0, Y, starts=[(0.3, 0.04, 0.1), (0.5, 0.06, 0.2)])
    refit = cir.cir_yield_curve(r0, cir.MATS, fit["kappa"], fit["theta"], fit["sigma"])
    assert np.sqrt(np.mean((refit - Y) ** 2)) < 2e-5                     # < 0.2 bp: curve is reproduced


@pytest.fixture(scope="module")
def result():
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return cir.evaluate()
    finally:
        os.chdir(cwd)


def test_headline_numbers_reproduce(result):
    s = result["scores"]
    assert s["CIR"]["flat_r2"] == pytest.approx(0.853, abs=0.005) and s["CIR++"]["flat_r2"] == pytest.approx(0.882, abs=0.005)
    assert s["CIR++"]["rmse_bps"] == pytest.approx(23.0, abs=0.6)


def test_cir_beats_every_trivial_baseline_out_of_sample(result):
    s = result["scores"]
    for name in ("flat (all = 3M yield)", "3M + median train spread", "per-maturity OLS on 3M"):
        assert s["CIR++"]["flat_r2"] > s[name]["flat_r2"] + 0.05, name
        assert s["CIR++"]["shape_r2"] > s[name]["shape_r2"], name
    assert s["CIR++"]["shape_r2"] > 0 > s["flat (all = 3M yield)"]["shape_r2"]      # only CIR++ predicts curve shape at all


def test_the_regime_shift_is_documented_by_the_data(result):
    g = result["regime"]
    assert g["train_2y_minus_3m_bps"] > 0 > g["test_2y_minus_3m_bps"]        # upward-sloping in training, inverted in test
    assert result["in_sample_flat_r2"] > result["scores"]["CIR"]["flat_r2"] + 0.08
    assert result["feller_2ktheta"] < result["feller_sigma2"]               # Feller violated, as the README states
