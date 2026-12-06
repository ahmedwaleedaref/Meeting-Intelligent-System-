"""AMI act-table loader on a tiny hand-written corpus: one scenario meeting, two speakers."""

from pathlib import Path

import pytest

from smi.data.ami.acts import (
    layers_present,
    parse_corpus,
    render_text,
    series_of,
)

NS = 'xmlns:nite="http://nite.sourceforge.net/"'
M = "XX1001a"


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'<?xml version="1.0" encoding="ISO-8859-1"?>\n<nite:root {NS}>\n{body}\n</nite:root>\n', encoding="latin-1")


def _words(agent: str, items: list[tuple[str, str, float | None, float | None]]) -> str:
    out = []
    for i, (kind, text, start, end) in enumerate(items):
        times = "" if start is None else f' starttime="{start}" endtime="{end}"'
        out.append(f'<{kind} nite:id="{M}.{agent}.words{i}"{times}>{text}</{kind}>')
    return "\n".join(out)


def _dact(agent: str, n: int, da: str, first: int, last: int) -> str:
    return (
        f'<dact nite:id="{M}.{agent}.dialog-act.x.{n}">'
        f'<nite:pointer role="da-aspect" href="da-types.xml#id({da})"/>'
        f'<nite:child href="{M}.{agent}.words.xml#id({M}.{agent}.words{first})..id({M}.{agent}.words{last})"/>'
        f"</dact>"
    )


def _act_ref(agent: str, n: int, n_last: int | None = None) -> str:
    ref = f"{M}.{agent}.dialog-act.xml#id({M}.{agent}.dialog-act.x.{n})"
    if n_last is not None:
        ref += f"..id({M}.{agent}.dialog-act.x.{n_last})"
    return ref


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "ami"
    _write(root / "corpusResources" / "meetings.xml",
           f'<meeting type="scenario" observation="{M}">'
           '<speaker nxt_agent="A" global_name="P1" role="PM"/><speaker nxt_agent="B" global_name="P2" role="ID"/>'
           '</meeting>')
    _write(root / "ontologies" / "da-types.xml",
           '<da-type nite:id="ami_da_4" name="inf"/><da-type nite:id="ami_da_6" name="sug"/>'
           '<da-type nite:id="ami_da_1" name="bck"/><da-type nite:id="ami_da_3" name="fra"/>')
    # A: "I'm done ." at 1.0 ; "let's go" at 5.0 ; a gap-only act at 9.0
    _write(root / "words" / f"{M}.A.words.xml", _words("A", [
        ("w", "I'm", 1.0, 1.2), ("w", "done", 1.2, 1.5), ("w", ".", 1.5, 1.5),
        ("w", "let's", 5.0, 5.2), ("w", "go", 5.2, 5.4),
        ("gap", "", 9.0, 9.5),
    ]))
    # B: "yeah" at 3.0 ; "we should do n't" -> tests clitic splitting of "don't" at 6.0
    _write(root / "words" / f"{M}.B.words.xml", _words("B", [
        ("w", "yeah", 3.0, 3.2),
        ("vocalsound", "", 6.0, 6.1), ("w", "we", 6.1, 6.2), ("w", "don't", 6.2, 6.4),
    ]))
    _write(root / "dialogueActs" / f"{M}.A.dialog-act.xml",
           _dact("A", 1, "ami_da_4", 0, 2) + _dact("A", 2, "ami_da_6", 3, 4) + _dact("A", 3, "ami_da_3", 5, 5))
    _write(root / "dialogueActs" / f"{M}.B.dialog-act.xml",
           _dact("B", 1, "ami_da_1", 0, 0) + _dact("B", 2, "ami_da_6", 1, 3))
    # extractive: A.1..A.2 (a range) and B.2
    _write(root / "extractive" / f"{M}.extsumm.xml",
           f'<extsumm nite:id="{M}.extsumm.x.1"><nite:child href="{_act_ref("A", 1, 2)}"/>'
           f'<nite:child href="{_act_ref("B", 2)}"/></extsumm>')
    _write(root / "abstractive" / f"{M}.abssumm.xml",
           f'<abstract><sentence nite:id="{M}.s.1">Overview.</sentence></abstract>'
           f'<actions><sentence nite:id="{M}.s.2">PM will go.</sentence></actions>'
           f'<decisions><sentence nite:id="{M}.s.3">Go.</sentence></decisions>')
    links = [("A", 2, "s.2"), ("A", 2, "s.3"), ("A", 2, "s.2"), ("B", 2, "s.1")]
    _write(root / "extractive" / f"{M}.summlink.xml", "\n".join(
        f'<summlink nite:id="{M}.summlink.x.{i}"><nite:pointer role="extractive" href="{_act_ref(a, n)}"/>'
        f'<nite:pointer role="abstractive" href="{M}.abssumm.xml#id({M}.{s})"/></summlink>'
        for i, (a, n, s) in enumerate(links)))
    return root


def test_rows_are_ordered_by_start_time_across_speakers(corpus: Path) -> None:
    rows = parse_corpus(corpus)
    assert [r["act_id"].split(".", 1)[1] for r in rows] == [
        "A.dialog-act.x.1", "B.dialog-act.x.1", "A.dialog-act.x.2", "B.dialog-act.x.2", "A.dialog-act.x.3"]
    assert [r["position"] for r in rows] == [0, 1, 2, 3, 4]


def test_fields(corpus: Path) -> None:
    first = parse_corpus(corpus)[0]
    assert first["meeting"] == M and first["series"] == "XX1001" and first["scenario"] is True
    assert first["role"] == "PM" and first["speaker"] == "P1" and first["agent"] == "A"
    assert (first["start"], first["end"]) == (1.0, 1.5)
    assert first["first_word"] == f"{M}.A.words0" and first["last_word"] == f"{M}.A.words2"
    assert first["gold_da"] == "inf" and first["n_words"] == 3


def test_text_matches_icsi_style(corpus: Path) -> None:
    texts = {r["act_id"].split(".", 1)[1]: r["text"] for r in parse_corpus(corpus)}
    assert texts["A.dialog-act.x.1"] == "I 'm done ."
    assert texts["A.dialog-act.x.2"] == "let 's go"
    assert texts["B.dialog-act.x.2"] == "we do n't"  # the vocalsound is dropped from the text
    assert texts["A.dialog-act.x.3"] == ""  # a gap-only act resolves, with no text


def test_extracted_ranges_and_links(corpus: Path) -> None:
    rows = {r["act_id"].split(".", 1)[1]: r for r in parse_corpus(corpus)}
    assert rows["A.dialog-act.x.1"]["extracted"] and rows["A.dialog-act.x.2"]["extracted"]
    assert rows["B.dialog-act.x.2"]["extracted"] and not rows["B.dialog-act.x.1"]["extracted"]
    assert rows["A.dialog-act.x.2"]["linked"] == ["actions", "decisions"]  # duplicate link counted once
    assert rows["B.dialog-act.x.2"]["linked"] == ["abstract"]
    assert rows["A.dialog-act.x.1"]["linked"] == []  # extracted, unlinked


def test_layers_present(corpus: Path) -> None:
    assert layers_present(corpus, M) == {"dialogue_acts": True, "extractive": True, "links": True}
    assert layers_present(corpus, "XX9999a") == {"dialogue_acts": False, "extractive": False, "links": False}


@pytest.mark.parametrize("meeting,series", [("ES2002a", "ES2002"), ("EN2001b", "EN2001"), ("IB4001", "IB4001")])
def test_series_of(meeting: str, series: str) -> None:
    assert series_of(meeting) == series


def test_render_text() -> None:
    assert render_text(["It's", "", "can't", "we'll", "."]) == "It 's ca n't we 'll ."


def test_split_covers_every_meeting_once() -> None:
    from smi.data.ami.split import EXCLUDED, SA_TRAIN, SB_DEV, SC_EVAL, split_of_meeting

    all_series = SA_TRAIN + SB_DEV + SC_EVAL + EXCLUDED
    assert len(all_series) == len(set(all_series))
    assert split_of_meeting("ES2002a") == "analysis"
    assert split_of_meeting("EN2002c") == "held_out"
    assert split_of_meeting("IB4005") == "excluded"
    with pytest.raises(KeyError):
        split_of_meeting("XX1001a")
