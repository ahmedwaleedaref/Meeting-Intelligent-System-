from pathlib import Path
from typing import TypedDict
from torch.utils.data import Dataset

from smi.jsonl import iter_jsonl
from smi.labels import LABELS


class SegmentItem(TypedDict):
    """
    one item = one target segment with its context window, shared by every model family.
    seg_id      : id of the target segment (join key with the harness)
    label       : index of the gold label in the dataset's label set (LABELS by default) ; None for the test split
    left        : texts of the segments before the target ; index 0 = closest , index k-1 = farthest
                  (reverse speaking order : renderers must reverse it before joining)
    target_text : text of the target segment
    right       : texts of the segments after the target ; index 0 = closest , index k-1 = farthest
    left_speakers  : speaker of each left segment , same order as left
    target_speaker : speaker of the target segment
    right_speakers : speaker of each right segment , same order as right
    """
    seg_id: str
    label: int | None
    left: list[str]
    target_text: str
    right: list[str]
    left_speakers: list[str]
    target_speaker: str
    right_speakers: list[str]


class SegmentDataset(Dataset):
    """
    every segment of one split of the per-meeting files (scripts/make_meeting_files.py),
    each with up to past_k segments before and future_k after it, clipped at meeting boundaries.
    no tokenizer and no rendering : items are plain text , so encoder , decoder and prompting share it.
    """

    def __init__(
        self,
        split_dir: str | Path,
        past_k: int,
        future_k: int,
        allow_test: bool = False,
        keep_labels: tuple[str, ...] | None = None,
        labels: tuple[str, ...] = LABELS,
    ) -> None:
        """
        split_dir  : a split folder (e.g. data/v4_meetings/val) ; every *.jsonl in it is one meeting
        past_k     : number of segments before the target (0 = none)
        future_k   : number of segments after the target (0 = none)
        allow_test : the test split is read only when True , and its items then have label None (PROTOCOL §7)
        keep_labels: if given , only segments whose gold label is in it become items (e.g. stage 2 of the
                     hierarchical model trains on non-"other" segments only) ; their context windows still
                     come from every segment of the meeting. None (default) = every segment.
        labels     : the label set ; an item's label is its index in it (default : the 7 LABELS ;
                     AMI_DA_LABELS for task D1)

        meetings are read in file-name order and segments in position order,
        so index i is the same segment on every machine.
        raises ValueError on : the test split without allow_test=True ,
                               a folder with no *.jsonl files ,
                               negative past_k / future_k ,
                               a label not in labels ,
                               keep_labels on the test split (its labels are hidden)
        """
        if past_k < 0 or future_k < 0:
            raise ValueError(f"past_k and future_k must be >= 0, got {past_k} and {future_k}")

        split_dir = Path(split_dir)
        # resolve() so that "test/.." tricks and symlinks are judged by the real folder, like load_gold
        is_test = split_dir.resolve().name == "test"
        if is_test and not allow_test:
            raise ValueError(f"{split_dir}: test split is read only with allow_test=True (PROTOCOL §7)")
        if is_test and keep_labels is not None:
            raise ValueError(f"{split_dir}: keep_labels needs gold labels , the test split has none")

        files = sorted(split_dir.glob("*.jsonl"))
        if len(files) == 0:
            raise ValueError(f"{split_dir}: no *.jsonl files in folder")

        data_list = []
        for file in files:
            # one file = one meeting ; its rows are already in position order (make_meeting_files.py)
            rows = []
            with open(file, "r", encoding="utf-8") as f:
                for line_no, row in iter_jsonl(f, where=f"{file.name} "):
                    rows.append(row)

            for i in range(len(rows)):
                row = rows[i]
                if keep_labels is not None and row["label"] not in keep_labels:
                    continue

                # previous segments, closest first, stop at the start of the meeting
                left = []
                left_speakers = []
                for step in range(1, past_k + 1):
                    j = i - step
                    if j < 0:
                        break
                    left.append(rows[j]["text"])
                    left_speakers.append(rows[j]["speaker"])

                # next segments, closest first, stop at the end of the meeting
                right = []
                right_speakers = []
                for step in range(1, future_k + 1):
                    j = i + step
                    if j >= len(rows):
                        break
                    right.append(rows[j]["text"])
                    right_speakers.append(rows[j]["speaker"])

                if is_test:
                    label = None
                else:
                    if row["label"] not in labels:
                        raise ValueError(f"{file.name}: seg_id {row['seg_id']!r} has label {row['label']!r}, not in {labels}")
                    label = labels.index(row["label"])

                item = SegmentItem(
                    seg_id=row["seg_id"],
                    label=label,
                    left=left,
                    target_text=row["text"],
                    right=right,
                    left_speakers=left_speakers,
                    target_speaker=row["speaker"],
                    right_speakers=right_speakers,
                )
                data_list.append(item)

        self.data = data_list


    def __len__(self) -> int:
        """number of segments in the split."""
        return len(self.data)

    def __getitem__(self, index: int) -> SegmentItem:
        """the index-th segment (meetings in file-name order , segments in position order) with its context."""
        return self.data[index]
