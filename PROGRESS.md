# total-perspective-vortex — progress

**Status: mandatory DONE & verified.** Custom CSP integrated into an sklearn
Pipeline; streaming prediction under 2s per chunk.

## Structure (the three phases the subject asks for)
- `preprocessing.py` — fetch PhysioNet EEGBCI motor-imagery runs (6/10/14) via MNE,
  band-pass 7–30 Hz (mu/beta), epoch around the cue → X (epochs×channels×times), y.
- `csp.py` — **Common Spatial Patterns from scratch** as an sklearn transformer
  (`BaseEstimator` + `TransformerMixin`): generalised eigendecomposition of the two
  class covariances → spatial filters → log-variance features. This is the required
  dimensionality-reduction algorithm.
- `train.py [subject]` — Pipeline(CSP → LDA), `cross_val_score` (prints per-fold +
  mean), fits and saves `model.pkl`.
- `predict.py [subject]` — plays epochs back as a **stream**, classifying each chunk
  individually and asserting each prediction lands in <2s; prints pred vs truth and
  running accuracy.

## Results
- Subject 1 cross-validation accuracy ≈ **0.64** (chance = 0.5) — a legitimate score
  for single-subject hands-vs-feet motor imagery with only 45 epochs; varies by subject.
- Synthetic CSP test (`test_tpv.py`) separates two spatial-variance classes at 1.00,
  proving the transformer is correct without a data download.

## Environment
Needs `mne` and `scikit-learn` (see `requirements.txt`) — installed in this session,
not present in the base image. Data auto-downloads to `~/mne_data` on first run.

**Verify:** `python3 test_tpv.py` (fast). Full run: `python3 train.py 1 && python3 predict.py 1`.

## Next (bonus, only if mandatory perfect)
- Fourier/wavelet features; multi-subject training; compare CSP vs PCA/ICA.
