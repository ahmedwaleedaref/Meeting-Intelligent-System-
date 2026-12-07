"""
Build the AMI dialogue-act data of task D1 : one JSONL file per meeting , grouped by split.

input  : an unpacked AMI NXT manual-annotations release (ami_public_manual_1.6.2) : words/ , dialogueActs/
output : <output>/{train,val,test}/<meeting>.jsonl , <output>/source.json

one line per dialogue act , sorted by position (same keys as scripts/make_meeting_files.py , plus start) :
{"seg_id": ..., "position": ..., "speaker": ..., "start": ..., "text": ..., "label": ...}
label is one of AMI_DA_LABELS (smi/labels.py).

splits : the AMI full-corpus partition (https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml) ,
restricted to the meetings that have dialogue acts ; every meeting not in VAL or TEST is train.

all meetings are parsed and checked before anything is written ; the output is written to a temporary
folder that is renamed only when complete , so a failed run never leaves a partial <output>.

usage :
PYTHONPATH=src python3 scripts/make_ami_meeting_files.py --ami-root <path>/ami_public_manual_1.6.2
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from smi.data.ami import meetings_with_dialogue_acts, parse_meeting
from smi.labels import AMI_DA_LABELS

DATA_VERSION = "ami_v1"
SPLITS = ("train", "val", "test")
VAL_SERIES = ("ES2003", "ES2011", "IS1008", "TS3004", "TS3006", "IB4001", "IB4002", "IB4003", "IB4004", "IB4010", "IB4011")
TEST_SERIES = ("ES2004", "ES2014", "IS1009", "TS3003", "TS3007", "EN2002")


def split_of(meeting: str) -> str:
    """the split of a meeting , from its series (the meeting name without the session letter)"""
    if meeting.startswith(VAL_SERIES):
        return "val"
    if meeting.startswith(TEST_SERIES):
        return "test"
    return "train"


def files_sha256(paths: list[Path]) -> str:
    """one hash over the names and bytes of the input files , in sorted order"""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ami-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(f"data/{DATA_VERSION}_meetings"))
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; delete it first to regenerate")
    partial = args.output.with_name(f".{args.output.name}.partial")
    if partial.exists():
        raise SystemExit(f"{partial} exists (left by an interrupted run); delete it first")

    meetings = {}
    dropped = Counter()
    seen_ids = set()
    for meeting in meetings_with_dialogue_acts(args.ami_root):
        rows, meeting_dropped = parse_meeting(args.ami_root, meeting)
        for row in rows:
            if row["seg_id"] in seen_ids:
                raise ValueError(f"duplicate seg_id {row['seg_id']!r}")
            if row["label"] not in AMI_DA_LABELS:
                raise ValueError(f"{row['seg_id']}: label {row['label']!r} not in {AMI_DA_LABELS}")
            seen_ids.add(row["seg_id"])
        meetings[meeting] = rows
        dropped.update(meeting_dropped)

    label_counts = {split: Counter() for split in SPLITS}
    for meeting, rows in meetings.items():
        for row in rows:
            label_counts[split_of(meeting)][row["label"]] += 1

    inputs = list((args.ami_root / "dialogueActs").glob("*.dialog-act.xml"))
    inputs += list((args.ami_root / "words").glob("*.words.xml"))
    source = {
        "data_version": DATA_VERSION,
        "corpus": "AMI",
        "labels": list(AMI_DA_LABELS),
        "inputs_sha256": files_sha256(inputs),
        "n_meetings": len(meetings),
        "n_rows": sum(len(rows) for rows in meetings.values()),
        "dropped": dict(sorted(dropped.items())),
        "meetings_by_split": {split: sorted(m for m in meetings if split_of(m) == split) for split in SPLITS},
        "label_counts_by_split": {
            split: {label: label_counts[split][label] for label in AMI_DA_LABELS} for split in SPLITS
        },
    }

    partial.mkdir(parents=True)
    try:
        for split in SPLITS:
            (partial / split).mkdir()
        for meeting, rows in meetings.items():
            with open(partial / split_of(meeting) / f"{meeting}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for row in rows:
                    out = {
                        "seg_id": row["seg_id"],
                        "position": row["position"],
                        "speaker": row["speaker_id"],
                        "start": row["start"],
                        "text": row["text"],
                        "label": row["label"],
                    }
                    f.write(json.dumps(out, ensure_ascii=False) + "\n")
        (partial / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(partial)
        raise
    partial.rename(args.output)

    for split in SPLITS:
        n_rows = sum(label_counts[split].values())
        print(f"{split:5} {len(source['meetings_by_split'][split]):3} meetings {n_rows:7} dialogue acts")
    print(f"dropped: {source['dropped']}")
    print(f"wrote {args.output} ({DATA_VERSION})")


if __name__ == "__main__":
    main()
