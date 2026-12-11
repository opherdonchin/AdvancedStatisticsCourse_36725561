"""Supplied code for Project 3: Kalman filtering and RTS smoothing.

In Google Colab, fetch and import this file with:

    import urllib.request; urllib.request.urlretrieve("https://raw.githubusercontent.com/opherdonchin/AdvancedStatisticsCourse_36725561/main/projects/P03_kalman_smoothing/supplied.py", "supplied.py"); import supplied

Contents
--------
Settings (fixed by the course; do not change or tune them):
    Q_RATE, R_VARIANCE, WINDOW, GAP_START, GAP_LENGTH,
    INITIAL_MEAN, INITIAL_COVARIANCE, H
Functions:
    transition(dt)            transition matrix F and process-noise covariance Q
    gap_mask()                which of the 100 measurements in a window are hidden
    load_windows(data_dir)    the prepared real-data windows (tuning and test)
    simulate(n_windows, seed) simulated windows with known true states
    uneven_times(seed)        one set of unevenly spaced measurement times
    exact_posterior(...)      exact posterior of every state by Gaussian conditioning

The data and the model settings are fixed by the course. The process-noise
rate q (Q_RATE) and the measurement-noise variance r (R_VARIANCE) were chosen
by the course on the tuning recordings (participants A and B) only; the test
recordings (participant C) were not used.

This file supplies only data, settings, a simulator and an exact reference. The
Kalman filter, the RTS smoother, the interpolation baseline and the scoring are
yours to write.

State order is (x position, y position, x velocity, y velocity).
Requires only the standard library, NumPy, SciPy and pandas.
"""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

__all__ = ["Q_RATE", "R_VARIANCE", "WINDOW", "GAP_START", "GAP_LENGTH",
           "INITIAL_MEAN", "INITIAL_COVARIANCE", "H", "transition", "gap_mask",
           "load_windows", "simulate", "uneven_times", "exact_posterior"]

GESTURE_URL = "https://archive.ics.uci.edu/static/public/302/gesture+phase+segmentation.zip"

Q_RATE = 2.15e-3          # q: process-noise rate (squared coordinate units per time unit^3)
R_VARIANCE = 2.59e-3      # r: measurement-noise variance (squared coordinate units)
WINDOW = 100              # measurements per window
GAP_START = 40            # zero-based index of the first hidden measurement (the 41st)
GAP_LENGTH = 20           # hidden measurements 41..60 (one-based)
INITIAL_MEAN = np.zeros(4)
INITIAL_COVARIANCE = 100.0 * np.eye(4)
H = np.hstack([np.eye(2), np.zeros((2, 2))])   # measurement matrix, shape (2, 4)


def transition(dt):
    """Transition matrix and process-noise covariance for a time step `dt`.

    The state is (x, y, vx, vy). Over a step of length dt the position advances
    by dt times the velocity, and the velocity changes by white-noise
    acceleration with rate Q_RATE.

    Parameters
    ----------
    dt : float
        Time between two successive measurements, in median measurement
        intervals (1 for regularly spaced times).

    Returns
    -------
    F : ndarray, shape (4, 4)
        Transition matrix [[I, dt I], [0, I]].
    Q : ndarray, shape (4, 4)
        Process-noise covariance
        Q_RATE * [[dt^3/3 I, dt^2/2 I], [dt^2/2 I, dt I]].
    """
    dt = float(dt)
    I = np.eye(2)
    Z = np.zeros((2, 2))
    F = np.block([[I, dt * I], [Z, I]])
    Q = Q_RATE * np.block([[dt ** 3 / 3 * I, dt ** 2 / 2 * I],
                           [dt ** 2 / 2 * I, dt * I]])
    return F, Q


def gap_mask():
    """Which measurements of a window are hidden.

    Returns
    -------
    mask : ndarray of bool, shape (100,)
        True at the 20 hidden measurements (zero-based indices 40..59, that is
        measurements 41 to 60), False elsewhere.
    """
    mask = np.zeros(WINDOW, dtype=bool)
    mask[GAP_START:GAP_START + GAP_LENGTH] = True
    return mask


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


def _decode_clock(t):
    """Decode the MMSSmmm timestamp field (minutes, seconds, milliseconds) to milliseconds.

    This is a course-adopted interpretation based on the clock rollovers in the
    data, not a documented convention of the data source.
    """
    t = np.asarray(t)
    if not np.all(np.isfinite(t)) or np.any(t < 0) or np.any(t != np.floor(t)):
        raise ValueError("Invalid clock field")
    if np.any(t % 100000 >= 60000):
        raise ValueError("Clock seconds field outside 0..59")
    decoded = (t // 100000) * 60000 + t % 100000
    if np.any(np.diff(decoded) <= 0):
        raise ValueError("Decoded clock not increasing")
    return decoded


def _read_recordings(zip_path):
    records = []
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist()
                       if re.search(r"_raw\.csv$", n, re.I) and not n.startswith("__MACOSX/"))
        if len(names) < 2:
            raise ValueError(f"Raw CSV files not found in archive: {z.namelist()}")
        for name in names:
            f = pd.read_csv(io.BytesIO(z.read(name)), skipinitialspace=True)
            f.columns = [str(c).strip().lower() for c in f.columns]
            required = ["timestamp", "lhx", "lhy"]
            if not set(required).issubset(f.columns):
                raise ValueError(f"{name}: expected {required}; got {f.columns.tolist()}")
            vals = f[required].apply(pd.to_numeric, errors="coerce").to_numpy()
            if not np.isfinite(vals).all():
                raise ValueError(f"{name}: non-numeric timestamp or position")
            t, y = _decode_clock(vals[:, 0]), vals[:, 1:]
            records.append((name, t, y))
    return records


def _windows(records, time_scale):
    out = []
    for name, t, y in records:
        for start in range(0, len(t) - WINDOW + 1, WINDOW):
            times = (t[start:start + WINDOW] - t[start]) / time_scale
            coords = y[start:start + WINDOW].copy()
            coords -= coords[0].copy()
            out.append((times, coords))
    return out


def load_windows(data_dir="data"):
    """Download (if needed) and prepare the real gesture windows.

    The Gesture Phase Segmentation archive is downloaded from the UCI Machine
    Learning Repository into `data_dir` (created if missing) the first time.
    Each recording's left-hand (x, y) positions are cut into consecutive,
    non-overlapping windows of 100 measurements; incomplete tails are dropped.
    Timestamps are decoded as minutes/seconds/milliseconds (MMSSmmm) and
    expressed in median measurement intervals of the tuning recordings, with
    each window starting at time 0. Positions are shifted so that the first
    measurement of each window is the origin (original coordinate units).

    Parameters
    ----------
    data_dir : str or Path
        Folder holding (or receiving) the downloaded `gesture.zip`.

    Returns
    -------
    dict with keys
        "tuning" : list of (times, positions)
            Windows from participants A and B. `times` has shape (100,),
            `positions` has shape (100, 2).
        "test" : list of (times, positions)
            Windows from participant C, same shapes.
        "tuning_recordings", "test_recordings" : list of str
            Names of the recordings used for each set.
        "time_scale" : float
            Median tuning measurement interval in milliseconds (one time unit).

    Notes
    -----
    `positions` contain ALL 100 measurements, including the hidden ones
    (gap_mask() is True). The hidden measurements may be used only for scoring.
    Do not give them to the interpolation baseline, the Kalman filter or the
    smoother.
    """
    path = _download(GESTURE_URL, Path(data_dir) / "gesture.zip")
    records = _read_recordings(path)

    def group(name):
        return re.split(r"\d", name.split("/")[-1].lower(), maxsplit=1)[0]

    held = sorted({group(r[0]) for r in records})[-1]   # participant C
    train = [r for r in records if group(r[0]) != held]
    test = [r for r in records if group(r[0]) == held]
    scale = float(np.median(np.concatenate([np.diff(r[1]) for r in train])))
    return {"tuning": _windows(train, scale),
            "test": _windows(test, scale),
            "tuning_recordings": [r[0] for r in train],
            "test_recordings": [r[0] for r in test],
            "time_scale": scale}


def simulate(n_windows=20, seed=202703):
    """Simulate windows from the course model, with known true states.

    Each window starts at rest at the origin: position (0, 0), velocity (0, 0).
    (INITIAL_MEAN and INITIAL_COVARIANCE are the filter's diffuse prior, not how
    the simulator starts.) The state then evolves through 99 transitions of one
    time unit with transition(1.0), giving 100 states, and measurements are
    formed as position plus Gaussian noise of variance R_VARIANCE per
    coordinate. The model settings are Q_RATE and R_VARIANCE.
    All 100 measurements are returned; the hidden ones are those where
    gap_mask() is True and may be used only for scoring.

    Parameters
    ----------
    n_windows : int
        Number of independent windows.
    seed : int
        Seed of the random generator (same seed, same data).

    Returns
    -------
    dict with keys
        "times" : ndarray, shape (100,)
            0, 1, ..., 99 (one unit apart; shared by all windows).
        "measurements" : ndarray, shape (n_windows, 100, 2)
            Noisy observed positions.
        "true_states" : ndarray, shape (n_windows, 100, 4)
            True (x, y, vx, vy) at each time.
    """
    rng = np.random.default_rng(seed)
    F, Q = transition(1.0)
    chol = np.linalg.cholesky(Q)
    z = np.zeros((n_windows, WINDOW, 4))
    for i in range(1, WINDOW):
        noise = rng.standard_normal((n_windows, 4)) @ chol.T
        z[:, i] = z[:, i - 1] @ F.T + noise
    y = z @ H.T + rng.normal(scale=np.sqrt(R_VARIANCE), size=(n_windows, WINDOW, 2))
    return {"times": np.arange(WINDOW, dtype=float),
            "measurements": y, "true_states": z}


def uneven_times(seed=202703):
    """One set of unevenly spaced measurement times.

    Returns
    -------
    times : ndarray, shape (100,)
        Increasing times starting at 0; each step is drawn uniformly from
        [0.6, 1.4] time units.
    """
    rng = np.random.default_rng(seed)
    return np.r_[0.0, np.cumsum(rng.uniform(0.6, 1.4, WINDOW - 1))]


def exact_posterior(times, measurements, mask):
    """Exact posterior of every state in a window, by Gaussian conditioning.

    The states of the whole window are jointly Gaussian under the course model
    (initial distribution INITIAL_MEAN, INITIAL_COVARIANCE; transitions
    transition(dt) with dt the gap between successive times; measurement noise
    R_VARIANCE). This function conditions that joint distribution on the
    visible measurements (mask False) and returns each state's marginal
    posterior. It works for any increasing times and is meant as a reference
    for checking your smoother on one window; it builds a (400 x 400) joint
    covariance, so it is slow for long windows.

    The result is exact in exact arithmetic. In double precision, for a
    100-state window with this prior, it is accurate to about 1e-7 in the
    posterior means and about 1e-9 in the covariances. Compare your smoother
    with it at an absolute tolerance of 1e-6.

    Parameters
    ----------
    times : array-like, shape (100,)
        Increasing measurement times.
    measurements : array-like, shape (100, 2)
        Measured positions. Values where `mask` is True are ignored.
    mask : array of bool, shape (100,)
        True at hidden measurements (see gap_mask()).

    Returns
    -------
    means : ndarray, shape (100, 4)
        Posterior mean of (x, y, vx, vy) at every time.
    covariances : ndarray, shape (100, 4, 4)
        Posterior covariance of the state at every time.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(measurements, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    n = len(t)
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be increasing")
    means = np.zeros((n, 4))
    means[0] = INITIAL_MEAN
    C = np.zeros((4 * n, 4 * n))
    C[:4, :4] = INITIAL_COVARIANCE
    for i, dt in enumerate(np.diff(t), start=1):
        F, Q = transition(dt)
        a = slice(i * 4, (i + 1) * 4)
        b = slice((i - 1) * 4, i * 4)
        means[i] = F @ means[i - 1]
        C[a, :i * 4] = F @ C[b, :i * 4]
        C[:i * 4, a] = C[a, :i * 4].T
        C[a, a] = F @ C[b, b] @ F.T + Q
    A = np.kron(np.eye(n), H)[np.repeat(~mask, 2)]
    S = A @ C @ A.T + R_VARIANCE * np.eye(A.shape[0])
    gain = solve(S, A @ C, assume_a="pos").T
    mean = means.ravel() + gain @ (y[~mask].ravel() - A @ means.ravel())
    post = C - gain @ A @ C
    blocks = np.stack([post[4 * i:4 * i + 4, 4 * i:4 * i + 4] for i in range(n)])
    return mean.reshape(n, 4), blocks
