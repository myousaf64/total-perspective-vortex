#!/usr/bin/env python3
"""predict.py [subject] — stream epochs through the trained pipeline (playback).

Simulates a real-time data stream: each epoch is classified on its own and the
prediction must be produced within 2 s of the chunk arriving (it is ~milliseconds
here). Prints predicted vs true per chunk and the running accuracy.
"""
import sys
import time
import pickle
import numpy as np
import preprocessing

MODEL_FILE = 'model.pkl'


def main():
    with open(MODEL_FILE, 'rb') as f:
        saved = pickle.load(f)
    pipe = saved['pipeline']
    subject = int(sys.argv[1]) if len(sys.argv) > 1 else saved['subject']

    X, y = preprocessing.epochs_xy(subject)
    print('epoch  [prediction]  [truth]  correct?')
    correct = 0
    for i, (epoch, truth) in enumerate(zip(X, y)):
        t0 = time.time()
        pred = pipe.predict(epoch[np.newaxis])[0]      # single-chunk "stream"
        dt = time.time() - t0
        assert dt < 2.0, f'prediction took {dt:.2f}s (>2s)'
        correct += int(pred == truth)
        print(f'{i:5d}   {pred:>10}   {truth:>6}   {"yes" if pred == truth else "no"}')
    print(f'accuracy: {correct / len(y):.4f} on {len(y)} epochs')


if __name__ == '__main__':
    main()
