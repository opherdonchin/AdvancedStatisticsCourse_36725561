"""Course-supplied code for Project 2 (factor analysis by EM, with PPCA as baseline).

Functions
---------
load_data(data_dir="data")          Download and prepare the real data.
simulate()                          Generate the simulated data.
map_objective(W, psi, S, N)         The mean negative log posterior both models minimize.
direct_map(W0, psi0, S, N)          Minimize that objective directly, without EM.
reference_reconstruction(x, mu, W, psi)
                                    Independent reconstruction, for checking your own.

Constants: SEED, K, PRIOR_RATE, PPCA_PRIOR_RATE.

The data and the settings are fixed by the course; do not change them.

In Colab, fetch and import this file with:

    import urllib.request; urllib.request.urlretrieve("https://raw.githubusercontent.com/opherdonchin/AdvancedStatisticsCourse_36725561/main/projects/P02_factor_analysis/supplied.py", "supplied.py"); import supplied
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve
from scipy.optimize import minimize

SEED = 202702
K = 5                      # number of latent factors, for both models
PRIOR_RATE = 40.0          # Gamma(1, 40) prior on each factor-analysis precision 1/psi_j
PPCA_PRIOR_RATE = 1200.0   # Gamma(1, 1200) prior on the PPCA precision 1/sigma^2 (30 * 40)

_D = 30
_HAR_URL = ("https://archive.ics.uci.edu/static/public/240/"
            "human+activity+recognition+using+smartphones.zip")
_FEATURE_NAMES = [f"{sensor}-{stat}()-{axis}"
                  for sensor in ("tBodyAcc", "tBodyGyro")
                  for stat in ("mean", "std", "mad", "max", "min")
                  for axis in "XYZ"]

# Corruption settings fixed by the course. The models must not use them, and
# your code must not read them: find the corrupted channels from the test data.
_EXTRA_SD = np.array([1.5 if f.startswith("tBodyAcc-") and f.endswith("-Y")
                      else 3.0 if f.startswith("tBodyGyro-") and f.endswith("-Z")
                      else 0. for f in _FEATURE_NAMES])
_SIM_BASE_SD = 0.15


# ----------------------------------------------------------------- data

def _download(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".part")
        try:
            with urllib.request.urlopen(url, timeout=120) as src, partial.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return path


def _open_archive(data_dir):
    path = _download(_HAR_URL, Path(data_dir) / "har.zip")
    with zipfile.ZipFile(path) as outer:
        nested = [n for n in outer.namelist() if n.lower().endswith("uci har dataset.zip")]
        if nested:
            return zipfile.ZipFile(io.BytesIO(outer.read(nested[0])))
    return zipfile.ZipFile(path)


def _member(z, suffix):
    matches = [n for n in z.namelist()
               if not n.startswith("__MACOSX/") and
               (n == suffix or n.endswith("/" + suffix))]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one archive member for {suffix}; found {matches}")
    return z.read(matches[0])


def _array(z, suffix):
    return np.loadtxt(io.BytesIO(_member(z, suffix)))


def load_data(data_dir="data"):
    """Download (if needed) and prepare the Human Activity Recognition data.

    The original archive is downloaded from the UCI repository into
    ``data_dir`` (created if missing) the first time; later calls reuse it.
    Thirty features are selected (five statistics of each of the six
    accelerometer and gyroscope channels) and standardized using the
    training windows' mean and standard deviation. Fixed extra Gaussian
    noise is then added to the features of two channels.

    Parameters
    ----------
    data_dir : str or path
        Folder in which the downloaded archive is kept.

    Returns
    -------
    dict with keys
        noisy_train : (7352, 30) array. Noisy training windows; fit on these.
        noisy_test : (2947, 30) array. Noisy test windows; reconstruct these.
        original_test : (2947, 30) array. The same test windows before noise,
            in standardized units. For scoring only.
        feature_names : list of 30 strings.
        train_subjects : (7352,) int array. Person behind each training window.
        test_subjects : (2947,) int array. Person behind each test window.
    """
    z = _open_archive(data_dir)
    with z:
        names = [line.split(maxsplit=1)[1].strip()
                 for line in _member(z, "features.txt").decode().splitlines() if line.strip()]
        idx = []
        for f in _FEATURE_NAMES:
            if names.count(f) != 1:
                raise ValueError(f"Feature {f} absent or ambiguous")
            idx.append(names.index(f))
        tr = _array(z, "train/X_train.txt")[:, idx]
        te = _array(z, "test/X_test.txt")[:, idx]
        subjects_tr = _array(z, "train/subject_train.txt").astype(int)
        subjects_te = _array(z, "test/subject_test.txt").astype(int)
    if np.intersect1d(subjects_tr, subjects_te).size:
        raise ValueError("Subject leakage")
    mu, sd = tr.mean(axis=0), tr.std(axis=0)
    if not np.all(np.isfinite(sd)) or np.any(sd < 1e-12):
        raise ValueError("Zero or invalid training feature scale")
    clean_train, clean_test = (tr - mu) / sd, (te - mu) / sd
    rng = np.random.default_rng(SEED)
    noisy_train = clean_train + rng.normal(size=clean_train.shape) * _EXTRA_SD
    noisy_test = clean_test + rng.normal(size=clean_test.shape) * _EXTRA_SD
    return {"noisy_train": noisy_train, "noisy_test": noisy_test,
            "original_test": clean_test, "feature_names": list(_FEATURE_NAMES),
            "train_subjects": subjects_tr, "test_subjects": subjects_te}


def simulate():
    """Generate the simulated data set (five Gaussian factors, known loadings).

    Returns
    -------
    dict with keys
        noisy_train : (1800, 30) array. Training windows; fit on these.
        noisy_test : (700, 30) array. Test windows; reconstruct these.
        original_test : (700, 30) array. The test windows without
            measurement noise. For scoring only.
        true_W : (30, 5) array. The loading matrix that generated the data.
        true_noise_variance : (30,) array. The true noise variance of each
            feature (the diagonal of the true Psi).
    Simulated feature j has the position of real feature j in ``load_data``.
    The extra noise is on the positions of the accelerometer Y and gyroscope
    Z features (columns 2, 5, 8, 11, 14 and 18, 21, 24, 27, 30, counting
    from 1).
    The generator is deterministic: every call returns the same data.
    """
    rng = np.random.default_rng(SEED)
    w = rng.normal(size=(_D, K))
    w = w / np.linalg.norm(w, axis=1, keepdims=True)
    clean = rng.normal(size=(2500, K)) @ w.T
    noise_sd = np.sqrt(_SIM_BASE_SD ** 2 + _EXTRA_SD ** 2)
    noisy = clean + rng.normal(size=clean.shape) * noise_sd
    return {"noisy_train": noisy[:1800], "noisy_test": noisy[1800:],
            "original_test": clean[1800:], "true_W": w,
            "true_noise_variance": noise_sd ** 2}


# ------------------------------------------------------- objective, optimizer

def _gaussian_nll(W, psi, S):
    """Mean Gaussian negative log likelihood from the sample covariance S."""
    C = W @ W.T + np.diag(psi)
    L = cholesky(C, lower=True)
    return float(.5 * (len(C) * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum()
                       + np.trace(cho_solve((L, True), S))))


def map_objective(W, psi, S, N):
    """Mean negative log posterior minimized by both models.

    With C = W W^T + diag(psi), the value is
    0.5 * [30 log(2 pi) + log det C + tr(C^-1 S)] + (40 / N) * sum_j 1 / psi_j.
    With a constant psi = sigma2 the prior term is 1200 / (N sigma2), which is
    the Gamma(1, 1200) PPCA prior on 1/sigma2 (``PPCA_PRIOR_RATE``).

    Parameters
    ----------
    W : (30, 5) array. Factor loadings.
    psi : (30,) array. Noise variance of each feature (all positive).
        For PPCA pass a constant vector, ``np.full(30, sigma2)``.
    S : (30, 30) array. Covariance of the training windows around their mean.
    N : int. Number of training windows.

    Returns
    -------
    float. The objective value (lower is better).
    """
    W = np.asarray(W, float)
    psi = np.asarray(psi, float)
    return _gaussian_nll(W, psi, S) + float(np.sum(PRIOR_RATE / psi)) / N


def _gradients(W, psi, S, N):
    C = W @ W.T + np.diag(psi)
    Ci = solve(C, np.eye(len(psi)), assume_a="pos")
    G = Ci - Ci @ S @ Ci
    return G @ W, .5 * np.diag(G) - PRIOR_RATE / psi ** 2 / N


def direct_map(W0, psi0, S, N):
    """Minimize ``map_objective`` directly, without EM.

    Uses L-BFGS-B with analytic gradients, optimizing the log of each noise
    variance so that variances stay positive. Use it to check that your EM
    reaches the same objective value.

    Parameters
    ----------
    W0 : (30, 5) array. Starting loadings (for example the PPCA fit).
    psi0 : (30,) array. Starting noise variances (positive).
    S : (30, 30) array. Covariance of the training windows around their mean.
    N : int. Number of training windows.

    Returns
    -------
    W : (30, 5) array. Optimized loadings.
    psi : (30,) array. Optimized noise variances.
    objective : float. ``map_objective(W, psi, S, N)`` at the optimum.
    """
    W0 = np.asarray(W0, float)
    psi0 = np.asarray(psi0, float)
    d, k = W0.shape

    def fg(theta):
        W = theta[:d * k].reshape(d, k)
        psi = np.exp(theta[d * k:])
        gw, gp = _gradients(W, psi, S, N)
        return map_objective(W, psi, S, N), np.r_[gw.ravel(), gp * psi]

    opt = minimize(fg, np.r_[W0.ravel(), np.log(psi0)], jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] * (d * k) + [(-20., 20.)] * d,
                   options={"maxiter": 20000, "ftol": 1e-14, "gtol": 1e-9, "maxls": 50})
    W = opt.x[:d * k].reshape(d, k)
    psi = np.exp(opt.x[d * k:])
    return W, psi, float(map_objective(W, psi, S, N))


# ------------------------------------------------------------ reconstruction

def reference_reconstruction(x, mu, W, psi):
    """Reference reconstruction mu + W E[z | x] for each row of x.

    Computed by conditioning the joint Gaussian of the factors and the
    features directly in feature coordinates, using the gain
    W^T (W W^T + diag(psi))^-1. Use it to check your own reconstruction
    function, for example with the true W and noise variances from
    ``simulate()``.

    Parameters
    ----------
    x : (n, 30) array. Windows to reconstruct, one per row.
    mu : (30,) array. Mean of the training windows (zeros for simulated truth).
    W : (30, 5) array. Factor loadings.
    psi : (30,) array. Noise variance of each feature.

    Returns
    -------
    (n, 30) array. The reconstructed (noise-free) features.
    """
    x = np.asarray(x, float)
    W = np.asarray(W, float)
    C = W @ W.T + np.diag(np.asarray(psi, float))
    gain = solve(C, W, assume_a="pos").T          # (K, 30)
    return mu + (x - mu) @ gain.T @ W.T
