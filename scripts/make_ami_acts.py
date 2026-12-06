"""
Task D, steps 1 and 4: build the AMI act table and the per-meeting folder the ICSI taggers predict on.

Inputs : the unzipped AMI manual annotations v1.6.2 (default data/raw/ami_manual)
Outputs:
    data/interim/ami/acts.jsonl          one row per dialogue act of every meeting (all splits), with `split`
    data/ami_meetings/test/<m>.jsonl     the acts with text, in the v4 meeting-file shape
                                         (seg_id = act_id , position , speaker , text , label = "other" placeholder);
                                         folder named test/ so SegmentDataset reads it only with allow_test=True
                                         and hides the placeholder label
    data/ami_meetings/source.json        data version, row count, SHA-256 of acts.jsonl
    data/ami_meetings.zip                the folder above, zipped for upload as a Kaggle dataset

Acts with no spoken words (gap / vocal-sound / disfluency-marker only; ~7k, almost all AMI "fra") are kept in
acts.jsonl but left out of the model input: there is nothing to tag. They are not context neighbours either.

    PYTHONPATH=src python scripts/make_ami_acts.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from smi.data.ami.acts import parse_corpus
from smi.data.ami.split import split_of_meeting

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_VERSION = "ami-manual-1.6.2-acts-v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ami-root", type=Path, default=PROJECT_ROOT / "data" / "raw" / "ami_manual")
    parser.add_argument("--acts-out", type=Path, default=PROJECT_ROOT / "data" / "interim" / "ami" / "acts.jsonl")
    parser.add_argument("--meetings-out", type=Path, default=PROJECT_ROOT / "data" / "ami_meetings")
    args = parser.parse_args()

    issues: list[str] = []
    rows = parse_corpus(args.ami_root, issues)
    for row in rows:
        row["split"] = split_of_meeting(row["meeting"])

    args.acts_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.acts_out, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    acts_sha = hashlib.sha256(args.acts_out.read_bytes()).hexdigest()

    test_dir = args.meetings_out / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    for old in test_dir.glob("*.jsonl"):
        old.unlink()
    by_meeting: dict[str, list[dict]] = {}
    for row in rows:
        if row["text"]:
            by_meeting.setdefault(row["meeting"], []).append(row)
    n_model_rows = 0
    for meeting, meeting_rows in sorted(by_meeting.items()):
        with open(test_dir / f"{meeting}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for position, row in enumerate(meeting_rows):  # already in time order
                f.write(json.dumps({
                    "seg_id": row["act_id"],
                    "position": position,
                    "speaker": row["speaker"],
                    "text": row["text"],
                    "label": "other",
                }, ensure_ascii=False) + "\n")
                n_model_rows += 1

    source = {
        "data_version": DATA_VERSION,
        "acts_sha256": acts_sha,
        "n_acts": len(rows),
        "n_model_rows": n_model_rows,
        "n_meetings": len(by_meeting),
        "note": "AMI acts with text for prediction only; `label` is a placeholder, never gold.",
        "reference_issues": issues,
    }
    (args.meetings_out / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")

    zip_path = args.meetings_out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(args.meetings_out / "source.json", "ami_meetings/source.json")
        for path in sorted(test_dir.glob("*.jsonl")):
            z.write(path, f"ami_meetings/test/{path.name}")

    print(f"{len(rows)} acts -> {args.acts_out} (sha256 {acts_sha[:12]}...)")
    print(f"{n_model_rows} acts with text in {len(by_meeting)} meetings -> {test_dir}")
    print(f"zip for Kaggle: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    print(f"reference issues: {issues}")


if __name__ == "__main__":
    main()
