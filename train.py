#!/usr/bin/env python3
"""train.py [subject] — cross-validate the CSP+LDA pipeline and save the model.

Builds an sklearn Pipeline(our CSP -> LDA), reports cross-validation accuracy,
then fits on all data and saves the model for predict.py.
"""
import sys
import pickle
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, ShuffleSplit
from csp import CSP
import preprocessing

MODEL_FILE = 'model.pkl'


def build_pipeline():
    return Pipeline([('csp', CSP(n_components=6)),
                     ('lda', LinearDiscriminantAnalysis())])


def main():
    subject = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    X, y = preprocessing.epochs_xy(subject)
    print(f'subject {subject}: X={X.shape}, classes={np.unique(y)}')

    pipe = build_pipeline()
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv)
    for i, s in enumerate(scores, 1):
        print(f'  fold {i}: {s:.4f}')
    print(f'cross_val accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})')

    pipe.fit(X, y)
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump({'pipeline': pipe, 'subject': subject}, f)
    print(f'saved {MODEL_FILE}')


if __name__ == '__main__':
    main()
