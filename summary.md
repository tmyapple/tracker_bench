# tracker_bench — Implementation Summary

## Overview

`tracker_bench` is a Python benchmarking tool for OpenCV trackers evaluated on MOT17. It supports SOT-mode, MOT-mode, debug/interactive mode, and offline detection via YOLOv8 ONNX.

## Architecture

```
tracker_bench/
  cli/          — argparse CLI with 7 subcommands
  config/       — Pydantic v2 models (strict), YAML presets
  datasets/     — MOT17 reader, GT parser, downloader, cache
  trackers/     — SOT/MOT ABCs, OpenCV legacy wrappers, registry, examples
  detectors/    — BaseDetector ABC, YOLOv8 ONNX detector, registry
  evaluation/   — SOT metrics, SOT/MOT runners, aggregations, reports, plots
    mot_metrics/ — TrackEval wrapper, MOTChallenge formatters
  debug/        — Interactive mode with ROI selection, overlay, video recorder
tests/          — 83 tests (pytest)
```

## Implemented Features

### Config System
- `BenchConfig` with nested `DatasetConfig`, `TrackerConfig`, `DetectorConfig`, `DebugConfig`, `OutputConfig`
- All models use `extra="forbid"` for strict validation
- `load_config()` from YAML, `merge_configs()` with deep merge
- 4 presets: `default.yaml`, `mot17_sot.yaml`, `mot17_mot.yaml`, `debug.yaml`

### CLI (`tracker-bench`)
- `download` — Download MOT17 dataset with SHA256 verification
- `list-datasets` — List registered datasets
- `list-trackers` — List registered trackers (SOT/MOT)
- `bench` — Run SOT or MOT benchmarks with config/CLI overrides
- `debug` — Interactive tracking with overlay, hotkeys, video export
- `detect` — Offline YOLOv8 detection, writes det.txt per sequence
- `report` — Regenerate reports from saved JSON results

### MOT17 Dataset Reader
- Parse `gt.txt` (frame, id, x, y, w, h, conf, class, visibility)
- Parse `seqinfo.ini` for sequence metadata
- SOT tracklet extraction with visibility/length filtering
- Auto-select best detector variant via IoU matching
- Frame loading (6-digit zero-padded JPG/PNG)

### SOT Trackers (5 OpenCV Legacy Wrappers)
- CSRT, KCF, MOSSE, MedianFlow, MIL
- Shared `_OpenCVLegacyTracker` base with `cv2.legacy` guard
- All registered in `TrackerRegistry`

### SOT Evaluation
- **Runner**: Initialize on first GT frame, track to end (never stop early), mark lost/found, per-frame `FrameResult` recording
- **Metrics**: IoU, center error, success curve + AUC, precision curve, Success@0.5/0.75, Precision@10/20px, failure count, FPS + latency stats (mean, p50, p95)
- **Aggregation**: Weighted mean across tracklets/sequences/datasets, NaN handling

### Reports & Plots
- CSV summary, per-sequence CSV
- JSON (Pydantic `model_dump`)
- Markdown leaderboard tables with `--metrics` filtering (sot/consistency/mot/all)
- matplotlib success/precision curves with multi-tracker overlay

### YOLOv8 ONNX Detector
- Letterbox 640x640 preprocessing (aspect-preserving)
- BGR→RGB, normalize 0-1, HWC→CHW
- ONNX Runtime inference with CUDA→CPU fallback
- Custom NMS implementation
- Rescale to original coordinates, class/confidence filtering
- Output in [x, y, w, h] format

### MOT Evaluation
- MOTChallenge format I/O (`write_mot_results`, `read_mot_results`)
- TrackEval wrapper: HOTA, IDF1, MOTA, MOTP, DetA, AssA, FP, FN, IDSW
- `MOTRunner` with full sequence iteration and prediction collection

### Debug/Interactive Mode
- ROI selection: `cv2.selectROI` GUI, `--roi x,y,w,h`, `--roi-file roi.json`
- Overlay: GT + prediction boxes, on-screen stats (FPS, IoU, error, failures)
- Hotkeys: pause/resume (space), step (n), quit (q), toggle overlay (o)
- `DebugRecorder`: per-frame CSV, AVI video export via OpenCV VideoWriter

### Example Trackers
- `StaticTracker` (SOT) — returns init bbox forever
- `NullMOTTracker` (MOT) — returns empty tracks

## Test Summary

**83 tests passing, 1 skipped** (onnxruntime env compatibility)

| Test File | Count | Description |
|---|---|---|
| test_config.py | 9 | Config defaults, strict mode, YAML loading, merge |
| test_mot_gt_parser.py | 7 | GT parsing, sequence listing, tracklet filtering |
| test_tracker_interfaces.py | 11 | ABC enforcement, OpenCV wrappers, registry |
| test_runner_sot.py | 2 | Mock tracker run, never-stop-early verification |
| test_iou.py | 9 | IoU (perfect, none, partial, zero-area, contained, symmetric), center error |
| test_sot_metrics.py | 7 | Success/precision curves, AUC bounds, compute_sot_metrics |
| test_aggregations.py | 6 | Weighted mean, NaN handling, list keys |
| test_reports.py | 5 | CSV, JSON, Markdown generation |
| test_compliance.py | 9 | SOT/MOT interface compliance (bbox shape, finite, reset, IDs) |
| test_detector.py | 8 | ABC, Detection fields, letterbox, NMS, registry |
| test_mot_formatter.py | 3 | Write/read roundtrip, parent dirs |
| test_debug.py | 6 | Recorder CSV/video, ROI parsing |
| test_trackeval_smoke.py | 1 | Placeholder |

## Commit History

1. `[Architect] Scaffold` — pyproject.toml, directory tree, CI workflow
2. `[Phase 2] Infrastructure` — Pydantic models, ABCs, registries, CLI skeleton, test stubs
3. `[Phase 3A] Config + MOT17` — Config loading, YAML presets, MOT17 reader, CLI wiring
4. `[QA] Config + parser tests` — 16 tests for config and MOT17 parser
5. `[Phase 3B] Trackers + Runner` — OpenCV wrappers, SOT runner, SOT metrics core
6. `[Phase 3C] Metrics + Reports` — Aggregations, reports (CSV/JSON/MD), plots
7. `[Phase 3D] Custom trackers` — Example trackers, compliance tests
8. `[Phase 3G/3E/3F] Detector + MOT + Debug` — YOLOv8, TrackEval, debug mode
9. `[QA] Lint fixes` — ruff auto-fixes, formatting cleanup

## Known Remaining Work

- ~10 E501 line-length lint issues (minor formatting)
- `test_trackeval_smoke.py` is still a placeholder (needs synthetic GT+predictions end-to-end test)
- Integration test (`test_integration.py`) not yet written
- Consistency metrics (IDF1/IDSW/Frag/TCS via motmetrics) not yet implemented in SOT runner
- `RunMeta.config_hash` and `git_commit` fields not auto-populated

## Dependencies

**Runtime**: opencv-contrib-python>=4.8, numpy>=1.24, pydantic>=2.0, pyyaml>=6.0, tqdm>=4.65, matplotlib>=3.7, torch>=2.0, onnxruntime>=1.15, trackeval>=0.1, motmetrics>=1.2, requests>=2.28

**Dev**: ruff, pytest, pytest-cov
