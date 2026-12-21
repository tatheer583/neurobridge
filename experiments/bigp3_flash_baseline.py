"""Evaluate flash discrimination on the publisher's Study B session split."""

import mne
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score

from eeg.data.bigp3 import inspect_session
from eeg.data.registry import get_data_dir


def load_flashes(path):
    with mne.io.read_raw_edf(path, preload=False, verbose="error") as raw:
        if not np.isclose(raw.info["sfreq"], 256, atol=0.01):
            raise ValueError("Expected 256 Hz Study B recordings")
        channels = tuple(name for name in raw.ch_names if name.startswith("EEG_"))
        eeg = raw.get_data(picks=list(channels), units="uV")
        begin, target = raw.get_data(picks=["StimulusBegin", "StimulusType"])
        if not np.isin(begin, [0, 1]).all() or not np.isin(target, [0, 1]).all():
            raise ValueError("Unexpected flash marker coding")
        starts = np.flatnonzero(np.diff(begin, prepend=0) == 1)
        starts = starts[(starts >= 32) & (starts + 160 <= eeg.shape[1])]
        features = []
        for start in starts:
            baseline = eeg[:, start - 32 : start].mean(axis=1, keepdims=True)
            epoch = eeg[:, start : start + 160] - baseline
            features.append(epoch.reshape(len(channels), 10, 16).mean(axis=2).ravel())
        return channels, np.asarray(features), target[starts], starts


def score_characters(path, starts, scores, labels):
    """Use flash membership and EEG scores for selection, then compare with the cue."""
    import re

    with mne.io.read_raw_edf(path, verbose="error") as raw:
        cells = [name for name in raw.ch_names if re.fullmatch(r".+_[1-6]_[1-6]", name)]
        cells.sort(key=lambda name: tuple(map(int, name.rsplit("_", 2)[1:])))
        membership = raw.get_data(picks=cells)[:, starts]
        cues = raw.get_data(picks=["CurrentTarget"])[0, starts].astype(int) - 1
    if len(cells) != 36 or np.any((cues < 0) | (cues >= 36)):
        raise ValueError("Unexpected checkerboard layout or cue")
    if not np.array_equal(membership[cues, np.arange(len(labels))], labels):
        raise ValueError("Cue and target flash markers disagree")
    # This session uses 250 ms flash spacing and a multi-second inter-character pause.
    trials = np.split(np.arange(len(scores)), np.flatnonzero(np.diff(starts) > 512) + 1)
    correct = 0
    for trial in trials:
        counts = membership[:, trial].sum(axis=1)
        if min(counts) == 0 or len(np.unique(cues[trial])) != 1:
            raise ValueError("Incomplete or ambiguous character trial")
        evidence = membership[:, trial] @ scores[trial] / counts
        correct += int(np.sum(evidence == evidence.max()) == 1 and evidence.argmax() == cues[trial[0]])
    return correct, len(trials)


def main():
    inspect_session()
    session = get_data_dir() / "bigp3bci/1.0.0/bigP3BCI-data/StudyB/B_01/SE001"
    train_x, train_y = [], []
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    montage = None
    for split in ("Train", "Test"):
        paths = sorted((session / split / "CB").glob("*.edf"))
        if len(paths) != (6 if split == "Train" else 3):
            raise ValueError(f"Unexpected file count in {split}")
        for path in paths:
            channels, features, labels, starts = load_flashes(path)
            if montage is not None and channels != montage:
                raise ValueError("Montage differs between runs")
            montage = channels
            if split == "Train":
                train_x.append(features)
                train_y.append(labels)
            else:
                score = model.decision_function(features)
                correct, trials = score_characters(path, starts, score, labels)
                print(
                    f"{path.stem}: {len(labels)} flashes, {int(labels.sum())} target, "
                    f"ROC AUC {roc_auc_score(labels, score):.3f}, characters {correct}/{trials}"
                )
        if split == "Train":
            model.fit(np.concatenate(train_x), np.concatenate(train_y))
            print(f"Trained on {sum(map(len, train_y))} flashes from {len(paths)} runs")


if __name__ == "__main__":
    main()
