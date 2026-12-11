"""Supplied code for Project 4: Bayesian inference in the last layer of a CNN.

In Colab, fetch this file with:

    import urllib.request; urllib.request.urlretrieve("https://raw.githubusercontent.com/opherdonchin/AdvancedStatisticsCourse_36725561/main/projects/P04_bayesian_last_layer/supplied.py", "supplied.py"); import supplied

Functions
---------
train_network(data_dir="data")   Train the course CNN once (under a minute on a CPU).
save_network(network, path, loss_per_epoch=None)
                                 Save the trained network (and its training loss) to a file.
load_network(path)               Load a saved network (its training loss as network.loss_per_epoch).
features(network, data_dir)      The 16 features (plus a constant 1) of the training subset and test set.
simulate()                       The simulated binary-classification problem.
reference_posterior(X_train, y_train, X_test)
                                 Numerical-integration reference for the simulated problem.
posterior_draws(theta_map, H, draws=DRAWS, seed=SEED)
                                 Draws from N(theta_map, H^-1), the course's fixed random draws.

The architecture, the training subset (1,200 images per category) and the
settings below are fixed by the course; do not change them. Fitting the final
layer, the Hessian, the Laplace approximation, prediction averaging and
scoring are your work and are not supplied. Sampling is supplied
(`posterior_draws`) so that everyone uses the same random draws.

Requires only NumPy, SciPy, PyTorch and torchvision.
"""
import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular
from scipy.special import expit, log_expit, logsumexp
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

SEED = 202704            # seed for the data subset, network training and simulation
TRAIN_PER_CLASS = 1200   # training images per category (12,000 in all)
FEATURES = 16            # number of features before the final layer
EPOCHS = 6               # training epochs
PRIOR_PRECISION = 1.0    # Gaussian prior N(0, 1) on every final-layer parameter
DRAWS = 256              # number of posterior draws S

__all__ = ["SEED", "TRAIN_PER_CLASS", "FEATURES", "EPOCHS", "PRIOR_PRECISION", "DRAWS",
           "CNN", "train_network", "save_network", "load_network", "features",
           "simulate", "reference_posterior", "posterior_draws"]


class CNN(nn.Module):
    """The course network: two conv blocks, a 16-feature layer, a 10-output final layer.

    `network.features(images)` returns the 16 features (after ReLU) and
    `network.head` is the final linear layer (10 outputs). `network(images)`
    returns the 10 logits.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(16 * 7 * 7, FEATURES), nn.ReLU())
        self.head = nn.Linear(FEATURES, 10)

    def forward(self, x):
        return self.head(self.features(x))


def _load_fashion(data_dir):
    """Fashion-MNIST train and test sets; downloads them into data_dir if missing."""
    train = FashionMNIST(str(data_dir), train=True, download=True, transform=ToTensor())
    test = FashionMNIST(str(data_dir), train=False, download=True, transform=ToTensor())
    return train, test


def _training_subset(train):
    """The fixed training subset: TRAIN_PER_CLASS images from each of the 10 categories."""
    labels = np.asarray(train.targets)
    rng = np.random.default_rng(SEED)
    ids = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == i), TRAIN_PER_CLASS, replace=False)
        for i in range(10)]))
    return Subset(train, ids.tolist())


def train_network(data_dir="data"):
    """Train the course CNN on the fixed 12,000-image training subset.

    Run this ONCE, then save the result with `save_network` and load it with
    `load_network` afterwards; do not retrain for each experiment. Training is
    deterministic given the seed (up to small floating-point differences between
    machines) and takes under a minute on a CPU (about 25 s with 2 threads in our test). Fashion-MNIST is downloaded into
    `data_dir` if it is not already there.

    Settings (fixed): Adam, learning rate 0.001, batches of 128, cross-entropy
    loss, 6 epochs, seed 202704.

    Returns
    -------
    network : CNN
        The trained network, in evaluation mode.
    loss_per_epoch : list of 6 floats
        Mean cross-entropy training loss in each epoch (averaged over the
        batches' images while the weights were changing), for your slides.
    """
    torch.manual_seed(SEED)
    train, _ = _load_fashion(data_dir)
    subset = _training_subset(train)
    loader = DataLoader(subset, batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), num_workers=0)
    network = CNN()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    loss_per_epoch = []
    for _ in range(EPOCHS):
        network.train()
        total = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(network(images), labels)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(labels)
        loss_per_epoch.append(total / len(subset))
    network.eval()
    return network, loss_per_epoch


def save_network(network, path, loss_per_epoch=None):
    """Save the network's weights to `path` (a file name such as "network.pt").

    Pass the `loss_per_epoch` returned by `train_network` to store it in the
    same file; `load_network` then returns it as `network.loss_per_epoch`.
    """
    if loss_per_epoch is None:
        torch.save(network.state_dict(), path)
    else:
        torch.save({"state_dict": network.state_dict(),
                    "loss_per_epoch": [float(v) for v in loss_per_epoch]}, path)


def load_network(path):
    """Load a network saved by `save_network` into a new CNN; returns it in evaluation mode.

    The returned network has the attribute `loss_per_epoch`: the list of
    per-epoch training losses if it was saved with the network, otherwise None.
    """
    saved = torch.load(path, map_location="cpu")
    network = CNN()
    if isinstance(saved, dict) and "state_dict" in saved:
        network.load_state_dict(saved["state_dict"])
        network.loss_per_epoch = saved["loss_per_epoch"]
    else:
        network.load_state_dict(saved)
        network.loss_per_epoch = None
    network.eval()
    return network


def features(network, data_dir="data"):
    """The 16 features of every training-subset and test image, with a constant 1 first.

    Parameters
    ----------
    network : CNN
        A trained network (from `train_network` or `load_network`).
    data_dir : str
        Where Fashion-MNIST is stored (downloaded if missing).

    Returns
    -------
    dict with
        X_train : array (12000, 17), float64. Column 0 is all ones (the bias);
                  columns 1-16 are the features h(x) of the fixed training subset.
        y_train : int array (12000,), category 0-9.
        X_test  : array (10000, 17), float64, same layout, for the full test set.
        y_test  : int array (10000,), category 0-9.
    Takes a few seconds.
    """
    train, test = _load_fashion(data_dir)
    subset = _training_subset(train)
    network.eval()

    def extract(dataset):
        xs, ys = [], []
        with torch.no_grad():
            for images, labels in DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0):
                xs.append(network.features(images).numpy().astype(np.float64))
                ys.append(labels.numpy())
        h = np.concatenate(xs)
        return np.column_stack([np.ones(len(h)), h]), np.concatenate(ys)

    X_train, y_train = extract(subset)
    X_test, y_test = extract(test)
    return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test}


def simulate():
    """The simulated binary problem with a known nonlinear feature and two coefficients.

    Inputs x are uniform on [-1.5, 1.5]^2; the feature is h(x) = x1^2 + x2^2 - 1;
    the label is 1 with probability sigmoid(0.2 + 1.5 h(x)). Deterministic (seed 202704).

    Returns
    -------
    dict with
        inputs_train : (100, 2) raw inputs x of the training points (for plotting).
        X_train      : (100, 2) design matrix: a column of ones, then h(x).
        y_train      : (100,) labels, 0 or 1.
        inputs_test  : (600, 2) raw inputs of the test points.
        X_test       : (600, 2) design matrix, as for training.
        y_test       : (600,) labels, 0 or 1.
        true_w       : (2,) true coefficients (intercept 0.2, slope 1.5).
        true_p_test  : (600,) true probability that each test label is 1.
    """
    rng = np.random.default_rng(SEED)
    x = rng.uniform(-1.5, 1.5, size=(700, 2))
    h = (x * x).sum(axis=1) - 1
    X = np.column_stack([np.ones(len(x)), h])
    true_w = np.array([0.2, 1.5])
    p = expit(X @ true_w)
    y = rng.binomial(1, p)
    return {"inputs_train": x[:100], "X_train": X[:100], "y_train": y[:100],
            "inputs_test": x[100:], "X_test": X[100:], "y_test": y[100:],
            "true_w": true_w, "true_p_test": p[100:]}


def reference_posterior(X_train, y_train, X_test, extent=8.0, points=241):
    """Numerical-integration reference for the simulated two-coefficient problem.

    The posterior over w = (intercept, slope) is proportional to
    prod_n sigmoid((2 y_n - 1) x_n . w) * N(w; 0, I) (prior precision 1). It is
    evaluated on a 241 x 241 grid over [-8, 8]^2 with trapezoidal weights and
    normalized; every other quantity is a sum over that grid. Takes about a second.

    Parameters
    ----------
    X_train : (n, 2) design matrix (ones, h(x)); y_train : (n,) labels 0/1;
    X_test : (m, 2) design matrix of the points to predict.

    Returns
    -------
    dict with
        axis       : (241,) grid values used for both coefficients.
        density    : (241, 241) normalized posterior probability mass at each
                     grid point; density[i, j] is for (intercept = axis[i],
                     slope = axis[j]). It sums to 1 (it is mass, not density
                     per unit area).
        mean       : (2,) posterior mean of (intercept, slope).
        cov        : (2, 2) posterior covariance.
        p_test     : (m,) posterior predictive probability that each test label is 1.
        edge_mass  : posterior mass on the outer grid boundary (should be ~0).
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)
    axes = np.linspace(-extent, extent, points)
    W = np.stack(np.meshgrid(axes, axes, indexing="ij"), axis=-1).reshape(-1, 2)
    logs = []
    for start in range(0, len(W), 1024):
        ww = W[start:start + 1024]
        logs.extend((log_expit((2 * y_train - 1)[None, :] * (ww @ X_train.T)).sum(axis=1)
                     - 0.5 * PRIOR_PRECISION * (ww * ww).sum(axis=1)).tolist())
    logweights = np.array(logs)
    tw = np.ones(points)
    tw[[0, -1]] = 0.5
    logweights += np.log(np.outer(tw, tw).ravel())
    p = np.exp(logweights - logsumexp(logweights))
    mean = p @ W
    cov = (W - mean).T @ ((W - mean) * p[:, None])
    p_test = np.concatenate([p @ expit(W @ X_test[i:i + 32].T) for i in range(0, len(X_test), 32)])
    edge = float(p[(np.abs(W) == extent).any(axis=1)].sum())
    return {"axis": axes, "density": p.reshape(points, points), "mean": mean, "cov": cov,
            "p_test": p_test, "edge_mass": edge}


def posterior_draws(theta_map, H, draws=DRAWS, seed=SEED):
    """Draws from the Laplace approximation N(theta_map, H^-1), with the course's fixed seed.

    With the lower Cholesky factor H = L L^T and standard-normal vectors
    eps = numpy.random.default_rng(seed).normal(size=(draws, d)), each draw is
    theta_map + solve(L^T, eps_s), whose covariance is H^-1.

    The draws depend on how the parameters are ordered, so give theta_map and H
    in this layout:
        simulated problem: theta = (intercept, slope), d = 2, matching the
            columns of X_train from `simulate`;
        real data: W of shape (10, 17), one row per class, column 0 the bias
            (matching column 0 of the features), flattened row by row:
            theta = W.ravel(), d = 170. Rows and columns of H in the same order.

    The first 256 of 512 draws (same seed) are the 256 draws, so
    `posterior_draws(theta_map, H, 2 * DRAWS)` extends the original draws.

    Parameters
    ----------
    theta_map : (d,) posterior mode.
    H : (d, d) Hessian of the negative log posterior at theta_map (positive definite).
    draws : number of draws S (default DRAWS = 256).
    seed : seed of the standard-normal vectors (default SEED).

    Returns
    -------
    (draws, d) array, one draw per row.
    """
    theta_map = np.asarray(theta_map, dtype=float)
    rng = np.random.default_rng(seed)
    L = cholesky(np.asarray(H, dtype=float), lower=True)
    eps = rng.normal(size=(draws, len(theta_map)))
    return theta_map + solve_triangular(L.T, eps.T).T
