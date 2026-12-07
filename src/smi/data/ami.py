"""Parser for AMI NXT dialogue acts (task D1): one row per labelled dialogue act, in time order.

AMI files used (paths relative to the unpacked ami_public_manual release):
  words/<meeting>.<speaker>.words.xml              : <w> tokens (punc="true" = punctuation) and non-word elements
  dialogueActs/<meeting>.<speaker>.dialog-act.xml  : <dact> = one word range + a da-aspect pointer to the ontology

A dialogue act is dropped (and counted) when it has no type pointer or no <w> words (e.g. only a laugh).
"""

from collections import Counter
from pathlib import Path
import re
import xml.etree.ElementTree as ElementTree

from smi.labels import AMI_DA_TYPE_TO_LABEL


NITE_ID = "{http://nite.sourceforge.net/}id"
NITE_CHILD = "{http://nite.sourceforge.net/}child"
NITE_POINTER = "{http://nite.sourceforge.net/}pointer"
# NXT uses both a single `id(...)` and an inclusive `id(...)..id(...)` range.
REFERENCE_PATTERN = re.compile(r"^(?P<file>[^#]+)#id\((?P<first>[^)]+)\)(?:\.\.id\((?P<last>[^)]+)\))?$")


def load_words(words_path: Path) -> tuple[list[dict], dict[str, int]]:
    """every element of one words file in document order : {"kind", "text", "punc", "start"} , and id -> index"""
    words = []
    index_by_id = {}
    for element in ElementTree.parse(words_path).getroot():
        source_id = element.get(NITE_ID)
        if source_id is None:
            continue
        start = element.get("starttime")
        index_by_id[source_id] = len(words)
        words.append({
            "kind": element.tag,
            "text": (element.text or "").strip(),
            "punc": element.get("punc") == "true",
            "start": float(start) if start else None,
        })
    return words, index_by_id


def join_words(words: list[dict]) -> str:
    """the <w> tokens joined with spaces , punctuation glued to the token before it ; other elements skipped"""
    tokens = []
    for word in words:
        if word["kind"] != "w" or not word["text"]:
            continue
        if word["punc"] and tokens:
            tokens[-1] = tokens[-1] + word["text"]
        else:
            tokens.append(word["text"])
    return " ".join(tokens)


def parse_meeting(ami_root: Path, meeting: str) -> tuple[list[dict], Counter]:
    """
    the labelled dialogue acts of one meeting , in time order.
    returns (rows , dropped) :
      rows    : [{"seg_id", "meeting", "position", "speaker_id", "start", "text", "label"}] , position = 0..n-1
      dropped : Counter of dropped acts by reason ("no_type" , "no_words")
    order = start time of the act's first timed element , then speaker , then the act's order in its file.
    raises ValueError on a word reference that does not resolve , an unknown ontology id ,
                      an act with words but no time at all , or a meeting with no dialogue-act files
    """
    act_files = sorted((ami_root / "dialogueActs").glob(f"{meeting}.*.dialog-act.xml"))
    if not act_files:
        raise ValueError(f"{meeting}: no dialogue-act files")

    acts = []
    dropped = Counter()
    for act_file in act_files:
        speaker = act_file.name.split(".")[1]
        words, index_by_id = load_words(ami_root / "words" / f"{meeting}.{speaker}.words.xml")

        for order, act in enumerate(ElementTree.parse(act_file).getroot().iter("dact")):
            seg_id = act.get(NITE_ID)

            selected = []
            for child in act.iter(NITE_CHILD):
                match = REFERENCE_PATTERN.fullmatch(child.get("href", ""))
                if match is None:
                    raise ValueError(f"{seg_id}: malformed word reference {child.get('href')!r}")
                first = index_by_id.get(match.group("first"))
                last = index_by_id.get(match.group("last") or match.group("first"))
                if first is None or last is None or first > last:
                    raise ValueError(f"{seg_id}: word reference {child.get('href')!r} does not resolve")
                selected.extend(words[first:last + 1])

            pointer = act.find(NITE_POINTER)
            if pointer is None:
                dropped["no_type"] += 1
                continue
            type_id = REFERENCE_PATTERN.fullmatch(pointer.get("href", "")).group("first")
            if type_id not in AMI_DA_TYPE_TO_LABEL:
                raise ValueError(f"{seg_id}: unknown dialogue-act type {type_id!r}")

            text = join_words(selected)
            if not text:
                dropped["no_words"] += 1
                continue

            starts = [word["start"] for word in selected if word["start"] is not None]
            if not starts:
                raise ValueError(f"{seg_id}: no timed element")

            acts.append({
                "seg_id": seg_id,
                "meeting": meeting,
                "speaker_id": speaker,
                "start": starts[0],
                "text": text,
                "label": AMI_DA_TYPE_TO_LABEL[type_id],
                "order": order,
            })

    acts.sort(key=lambda act: (act["start"], act["speaker_id"], act["order"]))
    rows = []
    for position, act in enumerate(acts):
        rows.append({
            "seg_id": act["seg_id"],
            "meeting": act["meeting"],
            "position": position,
            "speaker_id": act["speaker_id"],
            "start": act["start"],
            "text": act["text"],
            "label": act["label"],
        })
    return rows, dropped


def meetings_with_dialogue_acts(ami_root: Path) -> list[str]:
    """sorted names of the meetings that have at least one dialogue-act file"""
    names = set()
    for path in (ami_root / "dialogueActs").glob("*.dialog-act.xml"):
        names.add(path.name.split(".")[0])
    return sorted(names)
