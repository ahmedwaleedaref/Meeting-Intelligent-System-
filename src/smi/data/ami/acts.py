"""
Parse the AMI manual annotations (NXT, v1.6.2) into one row per dialogue act.

Each row carries the act's place in the meeting, its speaker and role, its word span and time span, its text
(rendered like the ICSI v4 files, so the ICSI taggers see familiar input), AMI's gold DA class (stored, not
analysed by task D), whether the act is in the extractive summary, and which abstractive-summary sections
(abstract / actions / decisions / problems) it is linked to.

Layout of the corpus folder (the unzipped ami_public_manual_1.6.2.zip):
    words/<meeting>.<agent>.words.xml               words with times
    dialogueActs/<meeting>.<agent>.dialog-act.xml   acts: a da-aspect pointer and a child word range
    extractive/<meeting>.extsumm.xml                acts in the extractive summary (single acts or ranges)
    extractive/<meeting>.summlink.xml               links: extracted act -> abstractive sentence
    abstractive/<meeting>.abssumm.xml               sentences grouped in abstract / actions / decisions / problems
    corpusResources/meetings.xml                    meeting type (scenario / nonscenario) and speaker roles
    ontologies/da-types.xml                         DA type ids -> names
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Any

from smi.data.nxt.parser import NITE_ID, REFERENCE_PATTERN, local_name, parse_time, resolve_word_range

SECTIONS = ("abstract", "actions", "decisions", "problems")
ITEM_TYPES = ("decisions", "actions", "problems")
GROUPS = ("linked_decisions", "linked_actions", "linked_problems", "abstract_only", "extracted_unlinked",
          "not_extracted", "linked_not_extracted")


def analysis_groups(row: dict[str, Any]) -> list[str]:
    """
    the task-D groups of one act (preregistration.md). An act linked to several item types is in each of them.
    linked_not_extracted (a source oddity) belongs to no analysis group and is left out.
    """
    if not row["extracted"]:
        return ["linked_not_extracted"] if row["linked"] else ["not_extracted"]
    items = [f"linked_{t}" for t in ITEM_TYPES if t in row["linked"]]
    if items:
        return items
    return ["abstract_only"] if row["linked"] == ["abstract"] else ["extracted_unlinked"]

# ICSI v4 text splits clitics off the word ("Let 's", "I 'm", "do n't"); AMI keeps them joined ("I'm").
# Splitting them here keeps the AMI input in the form the ICSI taggers were trained on.
_CLITIC = re.compile(r"(?i)(\w)(n't|'s|'m|'re|'ll|'ve|'d)\b")


def load_words(words_path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    one AMI words file in document order, with an id lookup. Unlike the ICSI reader, every element with an id
    counts (w, vocalsound, disfmarker, gap, ...): AMI acts may start or end on a gap. Only `w` becomes text.
    """
    words: list[dict[str, Any]] = []
    index_by_id: dict[str, int] = {}
    for element in ElementTree.parse(words_path).getroot():
        source_id = element.get(NITE_ID)
        if not source_id:
            continue
        index_by_id[source_id] = len(words)
        words.append(
            {
                "text": (element.text or "").strip(),
                "kind": local_name(element.tag),
                "start": parse_time(element.get("starttime")),
                "end": parse_time(element.get("endtime")),
            }
        )
    return words, index_by_id


def render_text(tokens: list[str]) -> str:
    """Join word tokens with single spaces and split clitics off, as in the ICSI v4 files."""
    text = " ".join(t for t in tokens if t)
    text = _CLITIC.sub(r"\1 \2", text)
    return re.sub(r"\s+", " ", text).strip()


def series_of(meeting: str) -> str:
    """Meeting series: ES2002a -> ES2002 (a scenario team), EN2001b -> EN2001, IB4001 -> IB4001."""
    return meeting[:-1] if meeting[-1].isalpha() and meeting[-1].islower() else meeting


def load_meeting_metadata(meetings_xml: Path) -> dict[str, dict[str, Any]]:
    """observation -> {"scenario": bool, "agents": {agent letter: {"role": str | None, "global_name": str}}}."""
    meta: dict[str, dict[str, Any]] = {}
    for meeting in ElementTree.parse(meetings_xml).getroot():
        if local_name(meeting.tag) != "meeting":
            continue
        agents = {}
        for speaker in meeting:
            if local_name(speaker.tag) == "speaker":
                agents[speaker.get("nxt_agent")] = {
                    "role": speaker.get("role"),
                    "global_name": speaker.get("global_name"),
                }
        meta[meeting.get("observation")] = {"scenario": meeting.get("type") == "scenario", "agents": agents}
    return meta


def load_da_types(da_types_xml: Path) -> dict[str, str]:
    """DA type id (e.g. ami_da_4) -> short name (e.g. inf). Class nodes (minor, task, ...) are included but unused."""
    return {
        element.get(NITE_ID): element.get("name")
        for element in ElementTree.parse(da_types_xml).getroot().iter()
        if local_name(element.tag) == "da-type" and element.get(NITE_ID)
    }


def _id_in_href(href: str) -> str | None:
    match = re.search(r"#id\(([^)]+)\)", href or "")
    return match.group(1) if match else None


def _expand(href: str, order: dict[str, list[str]], issues: list[str] | None = None) -> list[str]:
    """
    expand an act reference (single id or an inclusive id..id range inside one act file) to act ids.
    a range whose end comes before its start in file order (act files are not always in id order, e.g. IS1004c.A)
    keeps only its two endpoints, and is recorded in `issues`.
    """
    match = REFERENCE_PATTERN.fullmatch(href or "")
    if match is None:
        raise ValueError(f"malformed act reference: {href!r}")
    first, last = match.group("first"), match.group("last") or match.group("first")
    ids = order.get(match.group("file"))
    if ids is None or first not in ids or last not in ids:
        raise ValueError(f"unresolved act reference: {href!r}")
    i, j = ids.index(first), ids.index(last)
    if i > j:
        if issues is not None:
            issues.append(f"reversed_range:{href}")
        return [first, last]
    return ids[i : j + 1]


def meetings_with_acts(root: Path) -> list[str]:
    """Every meeting that has at least one dialog-act file, sorted."""
    return sorted({p.name.split(".")[0] for p in (root / "dialogueActs").glob("*.dialog-act.xml")})


def parse_meeting(
    root: Path,
    meeting: str,
    meta: dict[str, dict[str, Any]],
    da_types: dict[str, str],
    issues: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    every dialogue act of one meeting as a row, ordered by start time (ties: agent, then the act's order in its file).
    position = index in that order, which is the order the context windows use.
    """
    info = meta.get(meeting, {"scenario": False, "agents": {}})
    rows: list[dict[str, Any]] = []
    order: dict[str, list[str]] = {}  # act file name -> act ids in file order

    for act_path in sorted((root / "dialogueActs").glob(f"{meeting}.*.dialog-act.xml")):
        agent = act_path.name.split(".")[1]
        words, index_by_id = load_words(root / "words" / f"{meeting}.{agent}.words.xml")
        order[act_path.name] = []

        for file_index, dact in enumerate(ElementTree.parse(act_path).getroot()):
            if local_name(dact.tag) != "dact":
                continue
            act_id = dact.get(NITE_ID)
            order[act_path.name].append(act_id)

            gold_da = None
            child = None
            for sub in dact:
                if local_name(sub.tag) == "pointer" and sub.get("role") == "da-aspect":
                    gold_da = da_types.get(_id_in_href(sub.get("href")))
                elif local_name(sub.tag) == "child":
                    child = sub

            selected, flags = resolve_word_range(child, words, index_by_id)
            span = (None, None)
            if selected:  # the word reference resolved
                m = REFERENCE_PATTERN.fullmatch(child.get("href"))
                span = (m.group("first"), m.group("last") or m.group("first"))
            spoken = [w for w in selected if w["kind"] == "w"]
            timed = [w for w in selected if w["start"] is not None and w["end"] is not None]
            agent_info = info["agents"].get(agent, {})
            rows.append(
                {
                    "act_id": act_id,
                    "meeting": meeting,
                    "series": series_of(meeting),
                    "scenario": info["scenario"],
                    "agent": agent,
                    "speaker": agent_info.get("global_name") or f"{meeting}.{agent}",
                    "role": agent_info.get("role"),
                    "start": timed[0]["start"] if timed else None,
                    "end": timed[-1]["end"] if timed else None,
                    "first_word": span[0],
                    "last_word": span[1],
                    "n_words": len(spoken),
                    "text": render_text([w["text"] for w in spoken]),
                    "gold_da": gold_da,
                    "extracted": False,
                    "linked": [],
                    "flags": flags,
                    "_file_index": file_index,
                }
            )

    rows.sort(key=lambda r: (r["start"] if r["start"] is not None else float("inf"), r["agent"], r["_file_index"]))
    by_id = {}
    for position, row in enumerate(rows):
        row["position"] = position
        del row["_file_index"]
        by_id[row["act_id"]] = row

    _attach_summaries(root, meeting, by_id, order, issues)
    return rows


def _attach_summaries(
    root: Path, meeting: str, by_id: dict[str, dict], order: dict[str, list[str]], issues: list[str] | None
) -> None:
    """Set `extracted` and `linked` from the extractive summary and the summary links, when the files exist."""
    ext_path = root / "extractive" / f"{meeting}.extsumm.xml"
    if ext_path.exists():
        for element in ElementTree.parse(ext_path).getroot().iter():
            if local_name(element.tag) == "child":
                for act_id in _expand(element.get("href"), order, issues):
                    by_id[act_id]["extracted"] = True

    abs_path = root / "abstractive" / f"{meeting}.abssumm.xml"
    link_path = root / "extractive" / f"{meeting}.summlink.xml"
    if not (abs_path.exists() and link_path.exists()):
        return
    section_of: dict[str, str] = {}
    for section in ElementTree.parse(abs_path).getroot():
        name = local_name(section.tag)
        if name in SECTIONS:
            for sentence in section:
                section_of[sentence.get(NITE_ID)] = name

    for link in ElementTree.parse(link_path).getroot():
        if local_name(link.tag) != "summlink":
            continue
        acts, section = [], None
        for pointer in link:
            if pointer.get("role") == "extractive":
                acts = _expand(pointer.get("href"), order, issues)
            elif pointer.get("role") == "abstractive":
                section = section_of.get(_id_in_href(pointer.get("href")))
        if section is None:
            continue
        for act_id in acts:
            row = by_id[act_id]
            if section not in row["linked"]:
                row["linked"].append(section)
    for row in by_id.values():
        row["linked"].sort(key=SECTIONS.index)


def layers_present(root: Path, meeting: str) -> dict[str, bool]:
    """Which of the three layers the analysis needs exist for a meeting."""
    return {
        "dialogue_acts": any((root / "dialogueActs").glob(f"{meeting}.*.dialog-act.xml")),
        "extractive": (root / "extractive" / f"{meeting}.extsumm.xml").exists(),
        "links": (root / "extractive" / f"{meeting}.summlink.xml").exists()
        and (root / "abstractive" / f"{meeting}.abssumm.xml").exists(),
    }


def parse_corpus(root: Path, issues: list[str] | None = None) -> list[dict[str, Any]]:
    """Every act of every meeting with dialogue acts, meetings in sorted order. Reference problems go to `issues`."""
    meta = load_meeting_metadata(root / "corpusResources" / "meetings.xml")
    da_types = load_da_types(root / "ontologies" / "da-types.xml")
    rows: list[dict[str, Any]] = []
    for meeting in meetings_with_acts(root):
        rows.extend(parse_meeting(root, meeting, meta, da_types, issues))
    return rows
