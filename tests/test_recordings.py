import hashlib
import json
from pathlib import Path

from eeg.data import download


def test_verification_requires_matching_copies_and_counts_once(tmp_path):
    digest = hashlib.sha256(b"signal").hexdigest()
    plan = {"example": {"roots": ["a", "b"], "files": {"run": digest}, "additional": {"extra": digest}}}
    assert download.audit_cache(tmp_path, plan, False)["example"]["missing"] == ["run"]
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "run").write_bytes(b"signal")
        result = download.audit_cache(tmp_path, plan, True)["example"]
        assert result["verified"] == 1 and result["bytes"] == 6 and result["missing"] == ["extra"]
    (tmp_path / "b" / "run").write_bytes(b"wrong")
    result = download.audit_cache(tmp_path, plan, False)["example"]
    assert result["invalid"] == ["b/run"] and result["verified"] == 0


def test_benchmark_input_coverage():
    plan = json.loads(Path(download.__file__).with_name("recordings.json").read_text())
    assert set(plan) == {key for key, _ in download.MULTI_PLATFORM_CURATED}
    assert sum(len(row["files"]) for row in plan.values()) == 96
    assert sum(len(row["additional"]) for row in plan.values()) == 27
