"""Within-session adaptation on BNCI 008. Keep calibration and evaluation chronological."""

from eeg.data.bnci008 import Recording


def block(record, start, stop):
    if not 0 <= start < stop <= len(record.truth):
        raise ValueError("Invalid selection range")
    width = record.codes.shape[1] * record.codes.shape[2]
    flashes = slice(start * width, stop * width)
    return Recording(
        record.features[flashes], record.targets[flashes], record.codes[start:stop], record.truth[start:stop]
    )
