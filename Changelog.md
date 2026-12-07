# Changelog — Bone-R

Newest first; dates from git history. Model-level detail: `JOURNAL.md`, `MODEL_CARD.md`.

## Unreleased (branch `docs/claude-docs-and-model-cards`)
- Docs: add `CLAUDE.md`, `overview_architecture.md`, this changelog.

## 2026-12-06
- Docs: MODEL_CARD.md adds the v5 per-source hip result (sensitivity 0.674, JOURNAL.md Entry 008) and the external-validation section (pkdarabi sensitivity 0.300 vs 0.671 in-distribution, JOURNAL.md Entry 009). Stale "no external validation" and "hip gap open" statements updated. No new metrics computed; `scripts/external_val.py` not re-run (data not local).

## 2026-12-04
- CI: pytest with light deps and coverage gate; tests for `evaluate.py` and `inference.py` helpers; gate raised to 60.

## 2026-08-09
- Add MIT license.

## 2026-06-21
- v5: proximal-femur data added to close the hip blind spot.
- External validation: v5 generalises poorly (sensitivity 0.30 vs 0.67 in-distribution).
- Typing track passes 6–8 (pkdarabi merge helped; detect-crop-classify and RadImageNet refuted).
- Security: `torch.load` with `weights_only=True`.
- Cleanup: single `dataset_v5.yaml`; per-source evaluation.

## 2026-06-14
- v4: HUMERUS closes the shoulder gap (sensitivity 0.81 to 0.93).
- v3: GRAZPEDWRI-DX scale-up (sensitivity 0.56 to 0.81).
- Screening mode, stratified split, typing-track scaffolding, model card.

## 2026-06-13
- v1: multi-backbone detection and live comparison site.
