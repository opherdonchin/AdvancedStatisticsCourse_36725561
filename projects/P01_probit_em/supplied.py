"""Course-supplied code for Project 1 (probit regression by EM).

The data, the prior and the settings are fixed by the course; do not change them.

Functions
---------
load_data()                      breast-cancer masses, split and standardized
add_constant(x)                  put a column of ones first (for the intercept)
simulate()                       two-feature probit data with known coefficients
probit_map_objective(w, X, y)    the objective L(w) that both models minimize
reference_fit(X, y)              direct minimization of L(w), without EM

In Google Colab, download and import this file with:

    import urllib.request; urllib.request.urlretrieve("https://raw.githubusercontent.com/opherdonchin/AdvancedStatisticsCourse_36725561/main/projects/P01_probit_em/supplied.py", "supplied.py"); import supplied
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from scipy.stats import norm
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

SEED = 202701      # random seed fixed by the course
PRIOR_SD = 1.0     # standard deviation of the Gaussian prior on every coefficient


def load_data():
    """Return the prepared breast-cancer data as a dict.

    Keys:
      x_train (426, 30), x_test (143, 30): features, standardized with the
          training masses' mean and standard deviation (no constant column).
      y_train (426,), y_test (143,): diagnosis, 1 = malignant, 0 = benign.
      feature_names (30,): names of the features.
      mean (30,), scale (30,): the training mean and standard deviation used.
    The split is 25 % test, stratified by diagnosis, with the course seed.
    """
    ds = load_breast_cancer()
    y = (ds.target == 0).astype(int)  # scikit-learn codes malignant as 0; flip it
    train, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                   random_state=SEED, stratify=y)
    mean = ds.data[train].mean(axis=0)
    scale = ds.data[train].std(axis=0)
    return {"x_train": (ds.data[train] - mean) / scale, "y_train": y[train],
            "x_test": (ds.data[test] - mean) / scale, "y_test": y[test],
            "feature_names": np.asarray(ds.feature_names, dtype=str),
            "mean": mean, "scale": scale}


def add_constant(x):
    """Return x (n, d) as an (n, d + 1) array whose first column is all ones."""
    return np.column_stack((np.ones(len(x)), x))


def simulate():
    """Return simulated probit data as a dict.

    Keys:
      x_train (800, 2), x_test (400, 2): two correlated Gaussian features.
      y_train (800,), y_test (400,): labels, 0 or 1, drawn from the probit model.
      true_w (3,): true coefficients [intercept, slope 1, slope 2].
      true_p_test (400,): true probability that each test label is 1.
    Features have no constant column; use add_constant before fitting.
    """
    rng = np.random.default_rng(SEED)
    w = np.array([0.3, 1.2, -0.8])
    x = rng.multivariate_normal(np.zeros(2), [[1, .35], [.35, 1]], size=1200)
    p = ndtr(add_constant(x) @ w)
    z = add_constant(x) @ w + rng.normal(size=len(x))
    return {"x_train": x[:800], "y_train": (z[:800] > 0).astype(int),
            "x_test": x[800:], "y_test": (z[800:] > 0).astype(int),
            "true_w": w, "true_p_test": p[800:]}


def probit_map_objective(w, X, y):
    """Return L(w) = -sum_n log Phi(s_n * w.x_n) + 0.5 * ||w||^2 as a float.

    w: (d,) coefficients, intercept included. X: (n, d) features that already
    include the constant column. y: (n,) labels, 0 or 1; s_n = 2 y_n - 1.
    The prior has standard deviation PRIOR_SD = 1, so the penalty is 0.5 ||w||^2.
    """
    signed = 2 * np.asarray(y) - 1
    return float(-log_ndtr(signed * (X @ w)).sum() + 0.5 * (w @ w) / PRIOR_SD**2)


def _gradient(w, X, y):
    signed = 2 * np.asarray(y) - 1
    t = signed * (X @ w)
    ratio = np.exp(norm.logpdf(t) - log_ndtr(t))
    return -(X.T @ (signed * ratio)) + w / PRIOR_SD**2


def reference_fit(X, y):
    """Minimize probit_map_objective directly (BFGS from w = 0), not by EM.

    X (n, d) must include the constant column; y (n,) holds 0/1 labels.
    Returns (w, value): the (d,) coefficients and the objective at w.
    """
    res = minimize(probit_map_objective, np.zeros(X.shape[1]), args=(X, y),
                   jac=_gradient, method="BFGS",
                   options={"gtol": 1e-8, "maxiter": 3000})
    return res.x, float(probit_map_objective(res.x, X, y))
