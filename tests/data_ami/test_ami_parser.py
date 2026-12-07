"""Tests for src/smi/data/ami.py and scripts/make_ami_meeting_files.py (task D1) on a hand-written AMI meeting.

Run from the repo root:   python -m pytest tests/data_ami -v
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from smi.data.ami import meetings_with_dialogue_acts, parse_meeting
from smi.labels import AMI_DA_LABELS, AMI_DA_TYPE_TO_LABEL

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NITE = 'xmlns:nite="http://nite.sourceforge.net/"'


def write_words(root: Path, meeting: str, speaker: str, words: list[str]) -> None:
    """words are XML element strings without the nite:id , which is added in order (words0 , words1 , ...)"""
    lines = []
    for i, word in enumerate(words):
        tag_end = word.index(" ")
        lines.append(f'{word[:tag_end]} nite:id="{meeting}.{speaker}.words{i}"{word[tag_end:]}')
    body = "\n".join(lines)
    path = root / "words" / f"{meeting}.{speaker}.words.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'<?xml version="1.0"?>\n<nite:root {NITE}>\n{body}\n</nite:root>\n', encoding="utf-8")


def write_acts(root: Path, meeting: str, speaker: str, acts: list[tuple[str | None, str]]) -> None:
    """acts are (ontology id or None , word range like "0..2")"""
    lines = []
    for i, (type_id, word_range) in enumerate(acts, start=1):
        first, _, last = word_range.partition("..")
        href = f"{meeting}.{speaker}.words.xml#id({meeting}.{speaker}.words{first})"
        if last:
            href += f"..id({meeting}.{speaker}.words{last})"
        pointer = f'<nite:pointer role="da-aspect" href="da-types.xml#id({type_id})"/>' if type_id else ""
        lines.append(f'<dact nite:id="{meeting}.{speaker}.dialog-act.x.{i}">{pointer}<nite:child href="{href}"/></dact>')
    path = root / "dialogueActs" / f"{meeting}.{speaker}.dialog-act.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'<?xml version="1.0"?>\n<nite:root {NITE}>\n' + "\n".join(lines) + "\n</nite:root>\n",
                    encoding="utf-8")


@pytest.fixture
def ami_root(tmp_path: Path) -> Path:
    root = tmp_path / "ami"
    # speaker A : "Okay." at 1.0 , a laugh at 5.0 , "we keep it simple, right?" at 6.0
    write_words(root, "ES2002a", "A", [
        '<w starttime="1.0" endtime="1.2">Okay</w>',
        '<w starttime="1.2" endtime="1.2" punc="true">.</w>',
        '<vocalsound starttime="5.0" endtime="5.5" type="laugh"/>',
        '<w starttime="6.0" endtime="6.2">we</w>',
        '<w starttime="6.2" endtime="6.4">keep</w>',
        '<w starttime="6.4" endtime="6.5">it</w>',
        '<w starttime="6.5" endtime="6.9">simple</w>',
        '<w starttime="6.9" endtime="6.9" punc="true">,</w>',
        '<w starttime="7.0" endtime="7.2">right</w>',
        '<w starttime="7.2" endtime="7.2" punc="true">?</w>',
    ])
    write_acts(root, "ES2002a", "A", [("ami_da_9", "0..1"), ("ami_da_3", "2"), ("ami_da_6", "3..9")])
    # speaker B : "Yeah" at 3.0 (between A's acts) , and an act without a type pointer
    write_words(root, "ES2002a", "B", [
        '<w starttime="3.0" endtime="3.3">Yeah</w>',
        '<w starttime="8.0" endtime="8.3">mm</w>',
    ])
    write_acts(root, "ES2002a", "B", [("ami_da_1", "0"), (None, "1")])
    return root


def test_rows_are_in_time_order_across_speakers(ami_root):
    rows, _ = parse_meeting(ami_root, "ES2002a")
    assert [row["text"] for row in rows] == ["Okay.", "Yeah", "we keep it simple, right?"]
    assert [row["speaker_id"] for row in rows] == ["A", "B", "A"]
    assert [row["position"] for row in rows] == [0, 1, 2]


def test_labels_come_from_the_ontology(ami_root):
    rows, _ = parse_meeting(ami_root, "ES2002a")
    assert [row["label"] for row in rows] == ["ass", "bck", "sug"]


def test_acts_without_words_or_type_are_dropped_and_counted(ami_root):
    rows, dropped = parse_meeting(ami_root, "ES2002a")
    assert dropped == {"no_words": 1, "no_type": 1}
    assert "ES2002a.A.dialog-act.x.2" not in {row["seg_id"] for row in rows}  # the laugh


def test_unknown_ontology_id_raises(ami_root):
    write_acts(ami_root, "ES2002a", "B", [("ami_daclass_1", "0")])
    with pytest.raises(ValueError, match="unknown dialogue-act type"):
        parse_meeting(ami_root, "ES2002a")


def test_unresolved_word_reference_raises(ami_root):
    write_acts(ami_root, "ES2002a", "B", [("ami_da_1", "0..7")])
    with pytest.raises(ValueError, match="does not resolve"):
        parse_meeting(ami_root, "ES2002a")


def test_meetings_are_listed(ami_root):
    assert meetings_with_dialogue_acts(ami_root) == ["ES2002a"]


def test_type_map_covers_every_label_once():
    assert sorted(AMI_DA_TYPE_TO_LABEL.values()) == sorted(AMI_DA_LABELS)
    assert len(set(AMI_DA_LABELS)) == 15


def test_script_writes_meeting_files_by_split(ami_root, tmp_path):
    # ES2011 is a val series : a second meeting there checks the split assignment
    write_words(ami_root, "ES2011a", "A", ['<w starttime="1.0" endtime="1.2">Hi</w>'])
    write_acts(ami_root, "ES2011a", "A", [("ami_da_4", "0")])
    output = tmp_path / "out"
    subprocess.run(
        [sys.executable, "scripts/make_ami_meeting_files.py", "--ami-root", str(ami_root), "--output", str(output)],
        cwd=PROJECT_ROOT, env={"PYTHONPATH": str(PROJECT_ROOT / "src")}, check=True, capture_output=True,
    )
    train_rows = [json.loads(line) for line in (output / "train" / "ES2002a.jsonl").read_text().splitlines()]
    assert [row["label"] for row in train_rows] == ["ass", "bck", "sug"]
    assert set(train_rows[0]) == {"seg_id", "position", "speaker", "start", "text", "label"}
    assert (output / "val" / "ES2011a.jsonl").exists()
    source = json.loads((output / "source.json").read_text())
    assert source["data_version"] == "ami_v1"
    assert source["dropped"] == {"no_type": 1, "no_words": 1}
    assert source["label_counts_by_split"]["val"]["inf"] == 1
