# CLAUDE.md — Bone-R

Multi-dataset bone-fracture detector (YOLOv8m, shipped v5) with FastAPI `/detect`, plus documented negative results and a typing (fracture-type) side track. See `README.md`, `JOURNAL.md`, `MODEL_CARD.md`, `overview_architecture.md`.

## Claude role
**Reviewer / maintainer only.** No Anthropic API call at runtime. Claude helps with code, tests, evaluation runs and docs. It never produces a diagnosis.
- NEVER: report a metric not traceable to `evaluate.py` output or a `JOURNAL.md` entry. Unknown = `TODO`.
- NEVER: describe the tool as a medical device or as deployable. README states research/educational only, with poor out-of-distribution generalisation (external sensitivity 0.30 vs 0.67 in-distribution, Entry 009).
- NEVER: commit datasets (FracAtlas, GRAZPEDWRI, HUMERUS, HIP*, MURA) or weights not already tracked; respect dataset licences (see `analysis/data_sourcing_log.md`).
- Keep negative results (MURA ensemble, detect-crop-classify, RadImageNet) in the journal; do not delete them.

## Confidence and screening
Detections carry a score. Screening mode (`/detect?mode=screening`) trades specificity for recall. The portfolio three-band scheme (HIGH >= 0.80, AMBIGUOUS 0.55–0.79, LOW < 0.55) is **not implemented here**; `TODO` if a human-review routing layer is wanted. Note the best recall reached is ~0.895.

## Commands
```
pytest                                   # tests/, light deps (requirements-test.txt); CI coverage gate 60
python train.py --model yolov8m.pt --data dataset_v5.yaml --epochs 150 --imgsz 800 --batch 8 --name fracture_yolov8m_v5
python evaluate.py --weights <best.pt> --data dataset_v5.yaml --data-root dataset_v5 --split test --target-recall 0.90
python scripts/external_val.py           # out-of-distribution check
uvicorn app.main:app --port 8000
```

## Conventions
- Always report per-source and external numbers next to headline numbers.
- `torch.load(weights_only=True)` for torchvision checkpoints (security fix 2026-06-21).
- GPU: RTX 5060 8 GB.
- Palette for charts/UI: `#22d3ee`, `#f97316`, `#94a3b8`.

## Regulatory language (IEC 62304 / ISO 14971)
Research code. Lifecycle/risk vocabulary is used for design awareness only; no compliance claim.
