"""Tests for inference.py helpers. No model/ultralytics: fakes stand in."""

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

import inference  # noqa: E402
from inference import guess_type_and_severity, read_image, run_inference  # noqa: E402


def _png_bytes(w=4, h=3, mode="L"):
    buf = io.BytesIO()
    Image.new(mode, (w, h), 128).save(buf, format="PNG")
    return buf.getvalue()


def test_read_image_png_converts_to_rgb():
    arr = read_image(_png_bytes(), "x.PNG")
    assert arr.shape == (3, 4, 3) and arr.dtype == np.uint8


def test_read_image_dicom_without_pydicom(monkeypatch):
    monkeypatch.setattr(inference, "pydicom", None)
    with pytest.raises(RuntimeError, match="pydicom"):
        read_image(b"", "scan.dcm")


@pytest.mark.parametrize("pixels", [
    np.array([[0, 50], [100, 200]], dtype=np.uint16),   # normal range
    np.full((2, 2), 7, dtype=np.uint16),                 # flat -> max 0 after shift
])
def test_read_image_dicom_normalizes(monkeypatch, pixels):
    fake = SimpleNamespace(dcmread=lambda f: SimpleNamespace(pixel_array=pixels))
    monkeypatch.setattr(inference, "pydicom", fake)
    arr = read_image(b"", "scan.DICOM")
    assert arr.shape == (2, 2, 3) and arr.dtype == np.uint8
    assert arr.min() == 0
    assert arr.max() == (255 if pixels.max() > pixels.min() else 0)


@pytest.mark.parametrize("bbox,conf,ftype,sev", [
    ((0, 0, 40, 10), 0.1, "transverse/linear", "low"),        # aspect 4
    ((0, 0, 30, 30), 0.1, "comminuted/complex", "high"),      # area 0.09
    ((0, 0, 10, 10), 0.2, "localized/simple", "low"),         # score 0.24
    ((0, 0, 10, 10), 0.5, "localized/simple", "moderate"),    # score 0.54
    ((0, 0, 10, 10), 0.95, "localized/simple", "high"),       # score 0.99
])
def test_guess_type_and_severity(bbox, conf, ftype, sev):
    t, s = guess_type_and_severity(bbox, conf, 100, 100)
    assert t.startswith(ftype) and s.startswith(sev)


class _Arr(list):
    def tolist(self):
        return list(self)


class FakeModel:
    def __init__(self, boxes):
        self.boxes = boxes
        self.conf = None

    def predict(self, image, conf, verbose):
        self.conf = conf
        return [SimpleNamespace(boxes=[
            SimpleNamespace(xyxy=[_Arr(b)], conf=[c]) for b, c in self.boxes
        ])]


def test_run_inference_builds_detections():
    model = FakeModel([((1.234, 2.0, 41.26, 12.0), 0.123456)])
    dets = run_inference(model, np.zeros((100, 100, 3), np.uint8), conf=0.1)
    assert model.conf == 0.1
    assert len(dets) == 1
    d = dets[0].to_dict()
    assert d["bbox_xyxy"] == [1.2, 2.0, 41.3, 12.0]
    assert d["confidence"] == 0.1235
    assert d["fracture_type"].startswith("transverse")
    assert "not a diagnosis" in d["notes"]


def test_run_inference_no_boxes():
    assert run_inference(FakeModel([]), np.zeros((10, 10, 3), np.uint8)) == []
