"""Tests for evaluate.py helpers not covered by test_eval_metrics.py.

No model needed: _gather_image_predictions gets a fake with .predict().
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluate import (  # noqa: E402
    _gather_image_predictions,
    image_level_stats,
    load_csv_index,
    source_of,
)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        image_level_stats([1, 0], [1])


def test_load_csv_index(tmp_path):
    csv = tmp_path / "dataset.csv"
    csv.write_text(
        "image_id,hand,leg,hip,shoulder,mixed\n"
        "IMG0000001.jpg,1,0,0,0,0\n"
        "IMG0000002.jpg,0,0,0,1,0\n"
        "IMG0000003.jpg,0,0,0,0,0\n",
        encoding="utf-8",
    )
    assert load_csv_index(csv) == {
        "IMG0000001": "hand",
        "IMG0000002": "shoulder",
        "IMG0000003": "unknown",
    }


@pytest.mark.parametrize("name,expected", [
    ("0001_wri_123.png", "wrist"),
    ("anonim_Img_5.png", "humerus"),   # 'img' present but humerus wins
    ("femoral_neck_7.jpg", "hip"),
    ("Intertrochanteric_1.jpg", "hip"),
    ("000123_IMG0001547.png", "fracatlas"),
    ("random.png", "other"),
])
def test_source_of(name, expected):
    assert source_of(name) == expected


class FakeModel:
    """Predicts a box for any image whose name contains 'pos'."""

    def __init__(self):
        self.calls = []

    def predict(self, path, conf, verbose):
        self.calls.append((Path(path).name, conf))
        n = 1 if "pos" in Path(path).name else 0
        return [SimpleNamespace(boxes=[0] * n)]


def test_gather_image_predictions(tmp_path):
    img, lbl = tmp_path / "images", tmp_path / "labels"
    img.mkdir()
    lbl.mkdir()
    for name in ["a_pos.png", "b_neg.jpg", "c_pos.JPEG", "d_neg.png", "notes.txt"]:
        (img / name).write_bytes(b"")
    (lbl / "a_pos.txt").write_text("0 0.5 0.5 0.1 0.1\n")   # GT positive
    (lbl / "b_neg.txt").write_text("0 0.5 0.5 0.1 0.1\n")   # GT positive, missed
    (lbl / "c_pos.txt").write_text("   \n")                 # whitespace -> negative
    # d_neg has no label file -> negative

    model = FakeModel()
    files, y_true, y_pred = _gather_image_predictions(model, img, lbl, 0.25)

    assert files == ["a_pos.png", "b_neg.jpg", "c_pos.JPEG", "d_neg.png"]
    assert y_true == [1, 1, 0, 0]
    assert y_pred == [1, 0, 1, 0]
    assert all(conf == 0.25 for _, conf in model.calls)
