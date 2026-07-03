"""Common Spatial Patterns (CSP) — dimensionality reduction, implemented from scratch.

CSP finds spatial filters that maximise the variance of band-passed EEG for one
class while minimising it for the other, via the generalised eigenvalue problem
of the two class covariance matrices. Implemented as an sklearn transformer
(BaseEstimator + TransformerMixin) so it drops into a Pipeline, as the subject
requires. Only numpy/scipy linear algebra is used — the algorithm itself is ours.
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin


class CSP(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=6):
        self.n_components = n_components

    @staticmethod
    def _cov(epochs):
        """Average trace-normalised covariance over epochs of shape (n, ch, t)."""
        covs = []
        for e in epochs:
            c = e @ e.T
            covs.append(c / np.trace(c))
        return np.mean(covs, axis=0)

    def fit(self, X, y):
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError('CSP here handles binary classification')
        c1 = self._cov(X[y == classes[0]])
        c2 = self._cov(X[y == classes[1]])
        # generalised eigenproblem: c1 w = lambda (c1 + c2) w
        eigvals, eigvecs = eigh(c1, c1 + c2)
        order = np.argsort(eigvals)
        # take filters from both extremes (most discriminative for either class)
        idx = []
        for k in range(self.n_components):
            idx.append(order[k // 2] if k % 2 == 0 else order[-(1 + k // 2)])
        self.filters_ = eigvecs[:, idx].T          # (n_components, n_channels)
        return self

    def transform(self, X):
        out = np.empty((len(X), self.n_components))
        for i, e in enumerate(X):
            z = self.filters_ @ e                  # (n_components, t)
            var = np.var(z, axis=1)
            out[i] = np.log(var / var.sum())       # log-normalised band power
        return out
