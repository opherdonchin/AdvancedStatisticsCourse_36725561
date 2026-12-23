"""Supplied code for Project 5: multimodal VAE with product-of-experts inference.

Colab: download this file and import it with

    import urllib.request; urllib.request.urlretrieve("https://raw.githubusercontent.com/opherdonchin/AdvancedStatisticsCourse_36725561/main/projects/P05_multimodal_vae/supplied.py", "supplied.py"); import supplied

Functions
---------
load_data(data_dir="data")      Download and prepare the HAR data (acceleration A, gyroscope B).
simulate()                      Generate the simulated two-modality linear-Gaussian data.
exact_posterior(...)            Exact posterior of z given x_A (and optionally x_B), simulated data.
exact_conditional(...)          Exact distribution of x_B given x_A, simulated data.
exact_score(...)                Exact mean negative log density of x_B given x_A (the reference score).

Settings (constants in this module): SEED, LATENT_DIM_REAL, LATENT_DIM_SIMULATED,
HIDDEN_UNITS, EPOCHS, BATCH_SIZE, LEARNING_RATE, DECODER_SD, DRAWS, NOISE_SD.

The data and the settings are fixed by the course; use them as given. This file
supplies no model, training loop or score for the VAEs: you write those.
Requires only the standard library, NumPy and SciPy.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.stats import multivariate_normal

__all__ = [
    "SEED", "LATENT_DIM_REAL", "LATENT_DIM_SIMULATED", "HIDDEN_UNITS", "EPOCHS",
    "BATCH_SIZE", "LEARNING_RATE", "DECODER_SD", "DRAWS", "NOISE_SD",
    "load_data", "simulate", "exact_posterior", "exact_conditional", "exact_score",
]

# ---- Settings fixed by the course -----------------------------------------
SEED = 202705              # random seed for data generation and training
LATENT_DIM_REAL = 4        # dimension of z on the HAR data
LATENT_DIM_SIMULATED = 2   # dimension of z on the simulated data
HIDDEN_UNITS = 64          # one hidden layer of this width (ReLU) in every network
EPOCHS = 50                # training epochs
BATCH_SIZE = 128           # minibatch size
LEARNING_RATE = 1e-3       # Adam learning rate
DECODER_SD = 0.5           # fixed standard deviation of every decoder feature
DRAWS = 256                # number S of latent draws for the score (also try 2 * DRAWS)
NOISE_SD = 0.5             # noise standard deviation of the simulated data (simulate())

_HAR_URL = ("https://archive.ics.uci.edu/static/public/240/"
            "human+activity+recognition+using+smartphones.zip")


# ---- Real data -------------------------------------------------------------
def _open_har(data_dir):
    """Open the HAR archive, downloading it from UCI into data_dir if absent."""
    data_dir = Path(data_dir)
    path = data_dir / "har.zip"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".zip.part")
        try:
            with urllib.request.urlopen(_HAR_URL, timeout=120) as src, partial.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    with zipfile.ZipFile(path) as outer:
        nested = [n for n in outer.namelist() if n.lower().endswith("uci har dataset.zip")]
        if nested:
            return zipfile.ZipFile(io.BytesIO(outer.read(nested[0])))
    return zipfile.ZipFile(path)


def _member(z, suffix):
    matches = [n for n in z.namelist()
               if not n.startswith("__MACOSX/") and (n == suffix or n.endswith("/" + suffix))]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one archive member for {suffix}; found {matches}")
    return z.read(matches[0])


def _array(z, suffix):
    return np.loadtxt(io.BytesIO(_member(z, suffix)))


def load_data(data_dir="data"):
    """Download (if needed) and prepare the UCI Human Activity Recognition data.

    The original archive is fetched from the UCI repository and cached as
    ``data_dir/har.zip``; the course does not redistribute it. Each window has
    128 samples of body acceleration (modality A) and body gyroscope (modality
    B) on three axes. Every axis is cut into 16 blocks of 8 samples and each
    block is averaged, giving 48 features per modality (3 axes x 16 blocks,
    axis by axis). Each axis is then standardized (zero mean, unit standard
    deviation) with the mean and standard deviation of the training windows,
    pooled over its 16 blocks; the same numbers are applied to the test windows.

    Returns a dict:
        ``a_train``  (7352, 48) float array, acceleration, training windows
        ``b_train``  (7352, 48) float array, gyroscope, training windows
        ``a_test``   (2947, 48) float array, acceleration, test windows
        ``b_test``   (2947, 48) float array, gyroscope, test windows
        ``train_subjects`` (7352,) int array, the person behind each training window
        ``test_subjects``  (2947,) int array, the person behind each test window
    Training and test windows come from different people.
    """
    z = _open_har(data_dir)
    with z:
        def signals(split, sensor):
            channels = [_array(z, f"{split}/Inertial Signals/{sensor}_{axis}_{split}.txt")
                        for axis in "xyz"]
            if any(x.ndim != 2 or x.shape[1] != 128 for x in channels):
                raise ValueError("Unexpected HAR window shape")
            return np.concatenate([x.reshape(-1, 16, 8).mean(axis=2) for x in channels], axis=1)

        a, b = signals("train", "body_acc"), signals("train", "body_gyro")
        at, bt = signals("test", "body_acc"), signals("test", "body_gyro")
        ids = _array(z, "train/subject_train.txt").astype(int)
        it = _array(z, "test/subject_test.txt").astype(int)
    if not (len(a) == len(b) == len(ids) and len(at) == len(bt) == len(it)):
        raise ValueError("Inconsistent HAR array lengths")
    if np.intersect1d(ids, it).size:
        raise ValueError("Subject leakage between training and test")

    def standardize_axes(train, test):
        tr = train.reshape(-1, 3, 16)
        te = test.reshape(-1, 3, 16)
        mu = tr.mean(axis=(0, 2))
        sd = tr.std(axis=(0, 2))
        if np.any(sd < 1e-12):
            raise ValueError("Zero axis scale")
        return (((tr - mu[None, :, None]) / sd[None, :, None]).reshape(-1, 48),
                ((te - mu[None, :, None]) / sd[None, :, None]).reshape(-1, 48))

    a, at = standardize_axes(a, at)
    b, bt = standardize_axes(b, bt)
    return {"a_train": a, "b_train": b, "a_test": at, "b_test": bt,
            "train_subjects": ids, "test_subjects": it}


# ---- Simulated data ---------------------------------------------------------
def simulate():
    """Generate the simulated two-modality data (linear Gaussian, 2 latent dimensions).

    z ~ N(0, I) with two coordinates; x_A = W_A z + e_A and x_B = W_B z + e_B,
    where e_A, e_B have independent N(0, 0.5^2) entries (four features each).

    Returns a dict:
        ``a_train`` (3000, 4), ``b_train`` (3000, 4): training examples of x_A, x_B
        ``a_test``  (600, 4),  ``b_test``  (600, 4):  test examples of x_A, x_B
        ``W_A`` (4, 2), ``W_B`` (4, 2): the true loading matrices
        ``noise_sd`` 0.5 (``NOISE_SD``): the noise standard deviation (same for every feature)
    The latent z is not returned.
    """
    rng = np.random.default_rng(SEED)
    z = rng.normal(size=(3600, 2))
    wa = np.array([[1., .2], [.2, .8], [-.5, .7], [.6, -.4]])
    wb = np.array([[.2, 1.], [-.8, .3], [.6, .6], [-.3, .9]])
    a = z @ wa.T + NOISE_SD * rng.normal(size=(len(z), len(wa)))
    b = z @ wb.T + NOISE_SD * rng.normal(size=(len(z), len(wb)))
    return {"a_train": a[:3000], "b_train": b[:3000], "a_test": a[3000:], "b_test": b[3000:],
            "W_A": wa, "W_B": wb, "noise_sd": NOISE_SD}


# ---- Exact Gaussian reference ----------------------------------------------
def exact_posterior(W_A, W_B, noise_sd, a, b=None):
    """Exact posterior of z given x_A (and x_B, if given) for the simulated model.

    The model is z ~ N(0, I), x_A = W_A z + noise, x_B = W_B z + noise, with
    independent N(0, noise_sd^2) noise. The posterior is obtained by
    conditioning the joint Gaussian of (z, x) on the observed features.

    Arguments:
        W_A (4, 2), W_B (4, 2): loading matrices; noise_sd: noise standard deviation.
        a: (n, 4) array of x_A values (a single (4,) vector is also accepted).
        b: optional (n, 4) array of x_B values, one row per row of ``a``.
           If None, only x_A is used.

    Returns (means, covariance):
        means: (n, 2) array, the posterior mean of z for each row.
        covariance: (2, 2) array, the posterior covariance (the same for every row,
            because the model is linear Gaussian).
    """
    W_A = np.asarray(W_A, float)
    W_B = np.asarray(W_B, float)
    a = np.atleast_2d(np.asarray(a, float))
    if b is None:
        W, x = W_A, a
    else:
        b = np.atleast_2d(np.asarray(b, float))
        if len(b) != len(a):
            raise ValueError("a and b must have the same number of rows")
        W, x = np.vstack((W_A, W_B)), np.column_stack((a, b))
    # Joint of (z, x): Cov(x) = W W^T + sd^2 I, Cov(z, x) = W^T.
    S = W @ W.T + noise_sd ** 2 * np.eye(len(W))
    gain = solve(S, W, assume_a="pos").T          # Cov(z, x) Cov(x)^-1, shape (2, d)
    means = x @ gain.T
    covariance = np.eye(W.shape[1]) - gain @ W
    return means, covariance


def _conditional_parts(W_A, W_B, noise_sd):
    r = noise_sd ** 2
    Saa = W_A @ W_A.T + r * np.eye(len(W_A))
    Sab = W_A @ W_B.T
    Sbb = W_B @ W_B.T + r * np.eye(len(W_B))
    gain = solve(Saa, Sab, assume_a="pos").T      # Cov(b, a) Cov(a)^-1, shape (4, 4)
    return gain, Sbb - gain @ Sab


def exact_conditional(W_A, W_B, noise_sd, a):
    """Exact distribution of x_B given x_A for the simulated model.

    Obtained by conditioning the joint Gaussian of (x_A, x_B), whose marginal
    covariance blocks are W_A W_A^T + noise_sd^2 I, W_B W_B^T + noise_sd^2 I and
    W_A W_B^T (the prior of z is N(0, I)).

    Arguments:
        W_A (4, 2), W_B (4, 2), noise_sd as in ``simulate``;
        a: (n, 4) array of x_A values (a single (4,) vector is also accepted).

    Returns (means, covariance):
        means: (n, 4) array, the mean of x_B for each row of ``a``.
        covariance: (4, 4) array, the covariance of x_B given x_A (the same for
            every row).
    """
    W_A = np.asarray(W_A, float)
    W_B = np.asarray(W_B, float)
    a = np.atleast_2d(np.asarray(a, float))
    gain, covariance = _conditional_parts(W_A, W_B, noise_sd)
    return a @ gain.T, covariance


def exact_score(W_A, W_B, noise_sd, a, b):
    """Exact reference score: mean over rows of -log p(x_B | x_A).

    Each row's x_B is evaluated under the exact Gaussian conditional of x_B given
    that row's x_A (``exact_conditional``). Lower is better; this is the best
    value any method can reach on average, up to sampling variation of the test
    set. It is in nats per window (the density of the whole 4-feature vector).

    Arguments:
        W_A (4, 2), W_B (4, 2), noise_sd as in ``simulate``;
        a: (n, 4) array of x_A values; b: (n, 4) array of the actual x_B values.

    Returns a float.
    """
    b = np.atleast_2d(np.asarray(b, float))
    means, covariance = exact_conditional(W_A, W_B, noise_sd, a)
    if means.shape != b.shape:
        raise ValueError("a and b must have the same number of rows")
    logp = multivariate_normal.logpdf(b - means, mean=np.zeros(b.shape[1]), cov=covariance)
    return float(-np.mean(logp))
