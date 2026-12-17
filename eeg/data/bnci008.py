"""Native BNCI 2014-008 reader for chronological position replay."""

from pathlib import Path


def cohort_files(root: Path) -> list[Path]:
    folders = {p.parent for p in root.rglob("008-2014/A01.mat")}
    if len(folders) != 1:
        raise ValueError("Expected one 008-2014 directory with A01.mat under the data root")
    folder = folders.pop()
    paths = [folder / f"A{i:02}.mat" for i in range(1, 9)]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f"Incomplete cohort, missing {missing}")
    return paths
