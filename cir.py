"""CIR yield-curve reconstruction, calibration and baseline comparison (the notebook's method as importable, testable code).

Task: from the 3M yield alone, reconstruct the 6M, 9M, 1Y and 2Y zero-coupon yields on later dates.
Run:  python cir.py        (about 30 s; prints the CIR vs baselines table that the README quotes)
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")
COLS = ["ZC050YR", "ZC075YR", "ZC100YR", "ZC200YR"]
MATS = np.array([0.50, 0.75, 1.00, 2.00])


def cir_yield_curve(r0, taus, kappa, theta, sigma):
    """Closed-form CIR zero-coupon yields, shape (len(r0), len(taus))."""
    r0, taus = np.asarray(r0, float), np.maximum(np.asarray(taus, float), 1e-8)
    gamma = np.sqrt(kappa**2 + 2 * sigma**2)
    denom = (gamma + kappa) * (np.exp(gamma * taus) - 1) + 2 * gamma
    B = 2 * (np.exp(gamma * taus) - 1) / denom
    lnA = (2 * kappa * theta / sigma**2) * np.log(2 * gamma * np.exp((kappa + gamma) * taus / 2) / denom)
    return (r0[:, None] * B[None, :] - lnA[None, :]) / taus[None, :]


def calibrate(r0, Y, starts=None):
    """Multi-start Nelder-Mead on the pooled squared yield error, as in the notebook."""
    def objective(p):
        k, th, sg = p
        if k <= 0 or th <= 0 or sg <= 1e-12:
            return 1e10
        return np.mean((cir_yield_curve(r0, MATS, k, th, sg).ravel() - Y.ravel()) ** 2)

    starts = starts or [(k, th, sg) for k in [1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.5] for th in [100, 500, 1000, 5000] for sg in [0.3, 0.5, 0.7]]
    best_loss, best = 1e10, None
    for x0 in starts:
        res = minimize(objective, x0, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-10, "fatol": 1e-10})
        if res.fun < best_loss and all(p > 0 for p in res.x):
            best_loss, best = res.fun, res.x
    return {"kappa": float(best[0]), "theta": float(best[1]), "sigma": float(best[2]), "loss": float(best_loss)}


def _read(path):
    return pd.read_csv(path).rename(columns=lambda c: c.strip())


def score(Y, P, r0):
    return {"flat_r2": float(r2_score(Y.ravel(), P.ravel())), "rmse_bps": float(np.sqrt(mean_squared_error(Y.ravel(), P.ravel())) * 1e4),
            "per_maturity_r2": [float(r2_score(Y[:, i], P[:, i])) for i in range(Y.shape[1])],
            "bias_bps": float(np.mean(P - Y) * 1e4),
            # the curve SHAPE (yield minus the 3M input): the part a model must add beyond copying the input
            "shape_r2": float(r2_score((Y - r0[:, None]).ravel(), (P - r0[:, None]).ravel()))}


def evaluate(train_path="train_data.csv", test_path="test_data.csv", test3m_path="test_data_3M.csv", starts=None) -> dict:
    train, test, t3 = _read(train_path), _read(test_path), _read(test3m_path)
    assert train["Date"].iloc[-1] < test["Date"].iloc[0], "test must be later than train"
    r_tr, Y_tr = train["ZC025YR"].values, np.column_stack([train[c].values for c in COLS])
    r0, Y = t3["ZC025YR"].values, np.column_stack([test[c].values for c in COLS])
    p = calibrate(r_tr, Y_tr, starts)
    base = cir_yield_curve(r0, MATS, p["kappa"], p["theta"], p["sigma"])
    phi = np.median(Y_tr - cir_yield_curve(r_tr, MATS, p["kappa"], p["theta"], p["sigma"]), axis=0)
    preds = {"CIR": base, "CIR++": base + phi,
             "flat (all = 3M yield)": np.repeat(r0[:, None], len(MATS), axis=1),
             "3M + median train spread": r0[:, None] + np.median(Y_tr - r_tr[:, None], axis=0),
             "per-maturity OLS on 3M": np.column_stack([LinearRegression().fit(r_tr[:, None], Y_tr[:, i]).predict(r0[:, None]) for i in range(len(MATS))])}
    out = {"params": p, "scores": {k: score(Y, v, r0) for k, v in preds.items()}, "n_train": len(train), "n_test": len(test),
           "in_sample_flat_r2": float(r2_score(Y_tr.ravel(), cir_yield_curve(r_tr, MATS, p["kappa"], p["theta"], p["sigma"]).ravel())),
           "regime": {"train_3m_mean_pct": float(r_tr.mean() * 100), "test_3m_mean_pct": float(r0.mean() * 100),
                      "train_2y_minus_3m_bps": float((Y_tr[:, 3] - r_tr).mean() * 1e4), "test_2y_minus_3m_bps": float((Y[:, 3] - r0).mean() * 1e4)},
           "feller_2ktheta": 2 * p["kappa"] * p["theta"], "feller_sigma2": p["sigma"] ** 2}
    return out


if __name__ == "__main__":
    r = evaluate()
    print(f"train {r['n_train']} days, test {r['n_test']} later days. CIR params: kappa={r['params']['kappa']:.2e} theta={r['params']['theta']:.0f} sigma={r['params']['sigma']:.3f}")
    print(f"{'model':28s}{'flat R2':>9}{'RMSE bps':>10}{'shape R2':>10}{'bias bps':>10}   per-maturity R2 (6M 9M 1Y 2Y)")
    for k, s in r["scores"].items():
        print(f"{k:28s}{s['flat_r2']:9.4f}{s['rmse_bps']:10.2f}{s['shape_r2']:10.3f}{s['bias_bps']:+10.1f}   " + " ".join(f"{v:6.3f}" for v in s["per_maturity_r2"]))
    g = r["regime"]
    print(f"In-sample flat R2 {r['in_sample_flat_r2']:.4f}. Regime: 3M mean {g['train_3m_mean_pct']:.2f}% -> {g['test_3m_mean_pct']:.2f}%, 2Y-3M spread {g['train_2y_minus_3m_bps']:+.1f} -> {g['test_2y_minus_3m_bps']:+.1f} bps")
    print(f"Feller: 2*kappa*theta = {r['feller_2ktheta']:.4f} vs sigma^2 = {r['feller_sigma2']:.4f} ({'satisfied' if r['feller_2ktheta'] >= r['feller_sigma2'] else 'VIOLATED'})")
