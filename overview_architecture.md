# Architecture overview — Bone-R

## Purpose
Detect and localise fractures on X-rays (single class `fracture`). Research/educational; not a medical device.

## Pipeline
```
Sources: FracAtlas (COCO) | GRAZPEDWRI-DX | HUMERUS | proximal-femur  (MURA tested, rejected)
  -> scripts/*_to_yolo / ingest_*   (single-class YOLO labels; empty .txt = negative)
  -> scripts/preprocess.py          (repair truncated JPEG, CLAHE, 3-ch, DICOM window/level, aspect-preserving resize <=1024)
  -> scripts/make_splits.py --stratify (region-stratified train/val/test -> dataset_v5)
  -> train.py (YOLOv8m, 150 epochs, 800 px, batch 8)
  -> evaluate.py (mAP@0.5, mAP@0.5:0.95, screening sensitivity/specificity, per-region, per-source)
  -> inference.py + app/main.py (/detect)
```

## Components
| Path | Role |
|---|---|
| `train.py`, `train_torchvision.py` | YOLO and torchvision (Faster R-CNN, RetinaNet) training |
| `models/` | Swappable `Detector` interface over backbones |
| `evaluate.py`, `eval_ensemble.py`, `benchmark.py` | Metrics, ensemble, backbone comparison |
| `inference.py` | Load/decode PNG/JPG/DICOM, heuristic fracture type/severity from box geometry |
| `app/main.py` | FastAPI `/detect` (screening mode, optional nearby-clinic lookup via Maps key) |
| `ensemble.py`, `train_mura_cls.py` | MURA abnormality-classifier ensemble (rejected, kept for the record) |
| `train_typing.py`, `scripts/*typing*` | Fracture-type classification side track |
| `docs/` | Static comparison site; `site-data.yml` workflow validates its data |
| `tests/` | Helper, metric and screening-mode tests |

## Design decisions
- Region-by-region data growth to close blind spots (wrist, shoulder, hip); see `JOURNAL.md`.
- Screening mode for high recall; hip remains the weakest region (v5 per-source sensitivity 0.674).
- Single canonical `dataset_v5.yaml`; older configs removed.

## Known risks (ISO 14971-style, informal)
| Hazard | Cause | Control | Residual |
|---|---|---|---|
| Missed fracture | Recall ceiling ~0.895; hip weak | Screening mode, human review | Open |
| Over-trust in in-set numbers | OOD sensitivity 0.30 vs 0.67 | Reported prominently in README | Open |
| Paediatric skew | Wrist data is paediatric | Documented | Open |
| Misuse as diagnosis | API output looks clinical | Disclaimers; consult recommendation | Open |

## Verification (IEC 62304 language)
`tests/` plus `.github/workflows/tests.yml` (coverage gate 60). Model verification evidence lives in `evaluate.py` outputs and `JOURNAL.md`. Formal requirements spec: **TODO**.

## Claude / LLM components
None at runtime.
