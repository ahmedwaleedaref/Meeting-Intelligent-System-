"""Task D additions to scripts/trial_run.py : --predict-dir and --save-weights , on tiny random checkpoints (CPU).

The key check : predicting a copy of the val set after training must reproduce the selected epoch's own val
predictions. That only holds if the selected epoch's weights , not the last epoch's , are the ones loaded back.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

from scripts import trial_run
from tests.models.test_decoder import TOY_GOLD, make_decoder_checkpoint, make_encoder_checkpoint


@pytest.fixture
def settings(monkeypatch) -> dict:
    copy = dict(trial_run.SETTINGS)
    monkeypatch.setattr(trial_run, "SETTINGS", copy)
    return copy


@pytest.fixture(scope="module")
def roots(tmp_path_factory) -> tuple[Path, Path]:
    """(data_root with train/ val/ source.json , a predict folder named test/ holding the same val meetings)."""
    root = tmp_path_factory.mktemp("data")
    shutil.copytree(TOY_GOLD, root / "train")
    shutil.copytree(TOY_GOLD, root / "val")
    (root / "source.json").write_text(json.dumps({"data_version": "toy"}), encoding="utf-8")
    predict_dir = tmp_path_factory.mktemp("ami") / "test"
    shutil.copytree(TOY_GOLD, predict_dir)
    return root, predict_dir


def _run(monkeypatch, tmp_path: Path, roots, model_path: Path, *flags: str) -> Path:
    data_root, predict_dir = roots
    argv = ["trial_run.py", "--mode", "flat", "--seeds", "42", "--epochs", "3", "--fp32", "--lr", "1e-3",
            "--name", "run", "--data-root", str(data_root), "--model", str(model_path), "--out-dir", str(tmp_path),
            "--predict-dir", str(predict_dir), "--save-weights", *flags]
    monkeypatch.setattr(sys, "argv", argv)
    trial_run.main()
    return tmp_path / "run_seed42"


def _read(path: Path) -> dict[str, dict]:
    return {r["seg_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


@pytest.mark.parametrize("family", ["encoder", "decoder"])
def test_predictions_come_from_the_selected_epoch(settings, monkeypatch, tmp_path, roots, family):
    if family == "encoder":
        model_path, flags = make_encoder_checkpoint(tmp_path / "ckpt"), ()
    else:
        model_path, flags = make_decoder_checkpoint(tmp_path / "ckpt"), ("--family", "decoder", "--base-dtype", "fp32")
    run_dir = _run(monkeypatch, tmp_path / "runs", roots, model_path, *flags)

    val = _read(run_dir / "predictions.jsonl")
    predicted = _read(run_dir / "predict" / "predictions.jsonl")
    assert predicted.keys() == val.keys()
    for seg_id, record in val.items():
        assert predicted[seg_id]["label"] == record["label"]
        for label, score in record["scores"].items():
            assert predicted[seg_id]["scores"][label] == pytest.approx(score, abs=1e-5)

    summary = json.loads((run_dir / "predict" / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_predictions"] == summary["n_segments"] == len(val)
    assert summary["selected_epoch"] == json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["selected_epoch"]

    weights = run_dir / "weights"
    assert (weights / "selected_epoch.json").exists()
    if family == "encoder":
        assert (weights / "config.json").exists()
    else:
        assert (weights / "adapter_config.json").exists()  # adapters + head only , not the base


def test_restore_weights_copies_and_refuses_unknown_names():
    model = torch.nn.Linear(2, 2)
    saved = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
    trial_run.restore_weights(model, saved)
    assert all(torch.equal(p, torch.zeros_like(p)) for p in model.parameters())
    with pytest.raises(RuntimeError, match="missing"):
        trial_run.restore_weights(model, {"nope": torch.zeros(1)})
    with pytest.raises(RuntimeError):
        trial_run.restore_weights(model, {})


def test_predict_flags_refuse_hierarchical(settings, monkeypatch, tmp_path, roots):
    data_root, predict_dir = roots
    monkeypatch.setattr(sys, "argv", ["trial_run.py", "--mode", "hierarchical", "--data-root", str(data_root),
                                      "--model", "x", "--out-dir", str(tmp_path), "--save-weights"])
    with pytest.raises(ValueError, match="flat only"):
        trial_run.main()
