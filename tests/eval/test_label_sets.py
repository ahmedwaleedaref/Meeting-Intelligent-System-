"""The harness with a label set other than the 7 LABELS (task D1 : AMI_DA_LABELS).

Run from the repo root:   python -m pytest tests/eval/test_label_sets.py -v
"""

import json

import pytest

from smi.eval.evaluate import compute_metrics, evaluate
from smi.eval.gold import load_gold
from smi.eval.prediction_schema import PredictionFileError, load_predictions, write_predictions
from smi.labels import AMI_DA_LABELS, AMI_DA_TARGET_LABELS


def one_hot(label: str) -> dict[str, float]:
    return {name: 1.0 if name == label else 0.0 for name in AMI_DA_LABELS}


def write_split(split_dir, rows: list[tuple[str, str]]) -> None:
    split_dir.mkdir(parents=True)
    lines = [json.dumps({"seg_id": seg_id, "position": i, "speaker": "A", "text": "ok", "label": label})
             for i, (seg_id, label) in enumerate(rows)]
    (split_dir / "ES2011a.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (split_dir.parent / "source.json").write_text(json.dumps({"data_version": "ami_v1"}), encoding="utf-8")


def test_gold_with_ami_labels(tmp_path):
    write_split(tmp_path / "val", [("a", "inf"), ("b", "bck")])
    assert load_gold(tmp_path / "val", labels=AMI_DA_LABELS) == {"a": "inf", "b": "bck"}
    with pytest.raises(ValueError, match="not in"):
        load_gold(tmp_path / "val")  # the default set is still the 7 LABELS


def test_predictions_round_trip_with_ami_labels(tmp_path):
    records = {"a": {"label": "inf", "scores": one_hot("inf")}}
    write_predictions(records, tmp_path / "p.jsonl", labels=AMI_DA_LABELS)
    assert load_predictions(tmp_path / "p.jsonl", labels=AMI_DA_LABELS) == records
    with pytest.raises(PredictionFileError):
        load_predictions(tmp_path / "p.jsonl")  # 15 score keys are not the 7 LABELS


def test_metrics_are_named_by_class_count():
    gold = {"a": "inf", "b": "bck", "c": "sug"}
    records = {"a": {"label": "inf", "scores": one_hot("inf")},
               "b": {"label": "bck", "scores": one_hot("bck")},
               "c": {"label": "inf", "scores": one_hot("inf")}}
    metrics = compute_metrics(records, gold, AMI_DA_LABELS, AMI_DA_TARGET_LABELS)
    # F1 : inf 2/3 , bck 1 , sug 0 , the 12 absent classes 0
    assert metrics["primary"] == {"macro_f1_15": pytest.approx((2 / 3 + 1) / 15)}
    assert metrics["macro_f1_15"] == metrics["primary"]["macro_f1_15"]
    assert metrics["confusion"]["labels"] == list(AMI_DA_LABELS)
    assert len(metrics["confusion"]["counts"]) == 15


def test_evaluate_with_ami_labels(tmp_path):
    write_split(tmp_path / "val", [("a", "inf"), ("b", "bck")])
    records = {"a": {"label": "inf", "scores": one_hot("inf")}, "b": {"label": "bck", "scores": one_hot("bck")}}
    write_predictions(records, tmp_path / "p.jsonl", labels=AMI_DA_LABELS)
    result = evaluate(tmp_path / "p.jsonl", tmp_path / "val", tmp_path / "metrics.json",
                      labels=AMI_DA_LABELS, target_labels=AMI_DA_TARGET_LABELS)
    assert result["data_version"] == "ami_v1"
    assert result["per_class"]["inf"]["f1"] == 1.0
    assert result["primary"]["macro_f1_15"] == pytest.approx(2 / 15)
