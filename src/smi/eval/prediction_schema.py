import json

from smi.jsonl import iter_jsonl
from smi.labels import LABELS

REQUIRED_KEYS = {"seg_id", "label", "scores"}
SCORE_SUM_TOLERANCE = 1e-3


class PredictionFileError(ValueError):
    """Raised when a prediction file breaks the B1 schema."""


def validate_one_parsed_json(record, line_no=None, labels: tuple[str, ...] = LABELS) -> None:
    """
    this function should check :
    1. only 3 keys exist with name seg_id , label , scores
    2. type of value of each one of them  seg_id:str , label:str , scores : dict[str,float] or None ; seg_id and label cannot be empty
    3. the label belong to one of 7 labels
    4. if scores is not None : exactly the 7 label keys , each value a number in [0, 1] , sum is 1 within tolerance
    no need to check id duplication here
    labels : the label set (default : the 7 LABELS ; AMI_DA_LABELS for task D1)
    raises PredictionFileError on the first problem found
    """
    where = f"line {line_no}: " if line_no is not None else ""

    # 1. exactly the 3 keys
    if not isinstance(record, dict):
        raise PredictionFileError(f"{where}expected a JSON object, got {type(record).__name__}")
    keys = set(record)
    if keys != REQUIRED_KEYS:
        missing = sorted(REQUIRED_KEYS - keys)
        extra = sorted(keys - REQUIRED_KEYS)
        raise PredictionFileError(f"{where}wrong keys, missing={missing} extra={extra}")

    # 2. types
    seg_id, label, scores = record["seg_id"], record["label"], record["scores"]
    if not isinstance(seg_id, str) or not seg_id:
        raise PredictionFileError(f"{where}seg_id must be a non-empty string, got {seg_id!r}")
    if not isinstance(label, str) or not label:
        raise PredictionFileError(f"{where}label must be a non-empty string, got {label!r}")
    if scores is not None and not isinstance(scores, dict):
        raise PredictionFileError(f"{where}scores must be an object or null, got {type(scores).__name__}")

    # 3. label in the label set
    if label not in labels:
        raise PredictionFileError(f"{where}label {label!r} not in {labels}")

    # 4. scores
    if scores is None:
        return
    if set(scores) != set(labels):
        missing = sorted(set(labels) - set(scores))
        extra = sorted(set(scores) - set(labels))
        raise PredictionFileError(f"{where}scores has wrong keys, missing={missing} extra={extra}")
    for name, value in scores.items():
        # bool is a subclass of int, so reject it explicitly; NaN fails the range check
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise PredictionFileError(f"{where}score for {name!r} must be a number in [0, 1], got {value!r}")
    total = sum(scores.values())
    if abs(total - 1.0) > SCORE_SUM_TOLERANCE:
        raise PredictionFileError(f"{where}scores sum to {total}, expected 1 ± {SCORE_SUM_TOLERANCE}")

def load_predictions(path, labels: tuple[str, ...] = LABELS) -> dict[str , dict] : 
    records : dict[str , dict] = dict()
    has_scores = None  # set by the first record; a file is all-scores or all-null
    
    with open(path , 'r' , encoding='utf-8') as prediction_file :
        # blank lines skipped , invalid JSON and repeated keys raise PredictionFileError
        for line_no, parsed_record in iter_jsonl(prediction_file, error=PredictionFileError) :
            #from converting it we should do the validations
            validate_one_parsed_json(parsed_record, line_no, labels)
            seg_id = parsed_record['seg_id']
            if seg_id in records : 
                raise PredictionFileError(f"line {line_no}: duplicate seg_id {seg_id!r}")
            record_has_scores = parsed_record["scores"] is not None
            if has_scores is None:
                has_scores = record_has_scores
            elif record_has_scores != has_scores:
                raise PredictionFileError(f"line {line_no}: mixed file, some records have scores and some are null")
            temp_dict : dict = {
                "label" : parsed_record["label"],
                "scores":parsed_record["scores"]
            }
            records[seg_id] = temp_dict

        return records


def write_predictions(records: dict[str, dict], path, labels: tuple[str, ...] = LABELS) -> None:
    """
    the inverse of load_predictions : write records ({seg_id: {"label": ..., "scores": ...}} , e.g. from predict)
    as a B1 prediction file , one JSON object per line : {"seg_id": ..., "label": ..., "scores": ...}

    every record is checked with validate_one_parsed_json before anything is written ,
    so a broken file is never created (same rules as load_predictions , incl. all-scores or all-null).
    lines are sorted by seg_id , so the same predictions always give the same file.
    labels : the label set the records use (default : the 7 LABELS)
    raises PredictionFileError on an invalid record or a mixed file ;
    raises FileExistsError if path already exists : a run's files are never overwritten (PROTOCOL §4.3)
    """
    lines = []
    has_scores = None
    for seg_id in sorted(records):
        record = {"seg_id": seg_id, "label": records[seg_id]["label"], "scores": records[seg_id]["scores"]}
        validate_one_parsed_json(record, labels=labels)
        record_has_scores = record["scores"] is not None
        if has_scores is None:
            has_scores = record_has_scores
        elif record_has_scores != has_scores:
            raise PredictionFileError(f"seg_id {seg_id!r}: mixed records, some have scores and some are null")
        lines.append(json.dumps(record))

    # "x" = create a new file , fail if it already exists
    with open(path, "x", encoding="utf-8") as prediction_file:
        for line in lines:
            prediction_file.write(line + "\n")
