# total-perspective-vortex

A brain-computer interface pipeline over PhysioNet EEG motor-imagery data.
Common Spatial Patterns is implemented from scratch as a scikit-learn transformer
and combined with LDA. Streaming prediction stays under 2 seconds per chunk. A 42 Abu Dhabi project.

## Install

```
pip install -r requirements.txt    # mne, scikit-learn
```

## Run

```
python3 train.py 1      # cross-validate and save model.pkl
python3 predict.py 1    # replay epochs as a stream and classify each chunk
```

## Test

```
python3 test_tpv.py
```

Separates two synthetic spatial-variance classes at 1.00, proving the transformer
is correct without downloading any data.

## Results

Subject 1 cross-validation accuracy is about 0.64 against a chance level of 0.50.
That is a legitimate score for single-subject hands-versus-feet motor imagery with
45 epochs, and it varies by subject.

## Notes

- `preprocessing.py` fetches EEGBCI runs 6, 10 and 14, band-passes 7-30 Hz for the
  mu and beta rhythms, and epochs around the cue.
- `csp.py` is the required dimensionality reduction: a generalised eigen-
  decomposition of the two class covariances, giving spatial filters and
  log-variance features.
- Data downloads to `~/mne_data` on first run.
- `PROGRESS.md` is the development log.
