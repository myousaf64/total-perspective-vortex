"""Load and preprocess PhysioNet motor-imagery EEG (EEGBCI) with MNE.

Runs 6/10/14 are the motor-imagery task (imagine hands vs feet). We band-pass to
the mu/beta range (7-30 Hz) where motor imagery lives, epoch around the cue, and
return X = (n_epochs, n_channels, n_times) with binary labels.
"""
import numpy as np
import mne
from mne.datasets import eegbci

mne.set_log_level('ERROR')

MI_RUNS = [6, 10, 14]      # imagine opening/closing hands vs feet
FMIN, FMAX = 7.0, 30.0
TMIN, TMAX = -0.5, 2.5     # relative to cue (seconds)


def load_subject(subject, runs=MI_RUNS):
    paths = eegbci.load_data(subject, runs, update_path=True)
    raws = [mne.io.read_raw_edf(p, preload=True) for p in paths]
    raw = mne.io.concatenate_raws(raws)
    eegbci.standardize(raw)
    raw.set_montage('standard_1005', on_missing='ignore')
    raw.filter(FMIN, FMAX, fir_design='firwin')
    return raw


def epochs_xy(subject, runs=MI_RUNS):
    raw = load_subject(subject, runs)
    events, event_id = mne.events_from_annotations(raw)
    # keep the two motor-imagery classes (T1, T2), drop rest (T0)
    wanted = {k: v for k, v in event_id.items() if k in ('T1', 'T2')}
    epochs = mne.Epochs(raw, events, wanted, TMIN, TMAX, baseline=None,
                        picks='eeg', preload=True)
    X = epochs.get_data(copy=True)
    y = epochs.events[:, 2]
    return X.astype(np.float64), y
