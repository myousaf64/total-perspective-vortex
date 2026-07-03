"""Fast self-check for the CSP transformer (no download). Run: python3 test_tpv.py

Builds synthetic two-class EEG-like data where the discriminative information is
the *spatial variance* (class A varies on channel 0, class B on channel 1) — the
exact structure CSP is designed to find. CSP + LDA should then separate them.
"""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from csp import CSP

rng = np.random.default_rng(0)


def make(n, hi_channel, n_ch=4, n_t=200):
    out = []
    for _ in range(n):
        e = rng.normal(0, 0.3, (n_ch, n_t))
        e[hi_channel] = rng.normal(0, 3.0, n_t)   # this class varies on hi_channel
        out.append(e)
    return np.array(out)


def main():
    X = np.concatenate([make(40, 0), make(40, 1)])
    y = np.array([0] * 40 + [1] * 40)

    csp = CSP(n_components=2).fit(X, y)
    Z = csp.transform(X)
    assert Z.shape == (80, 2), Z.shape

    pipe = make_pipeline(CSP(n_components=4), LinearDiscriminantAnalysis())
    acc = cross_val_score(pipe, X, y, cv=5).mean()
    print(f'synthetic CSP+LDA cross-val accuracy: {acc:.4f}')
    assert acc > 0.9, f'CSP failed to separate the two variance patterns ({acc:.4f})'
    print('OK: CSP transformer works')


if __name__ == '__main__':
    main()
