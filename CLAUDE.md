# Tracking Evaluation

## Project State
Fully implemented — all core features complete, 100 tests passing.

## Repository
- Remote: `origin` → `../repos/tracking_evaluation.git`
- Branch: `master`
- Package: `tracker_bench` / CLI: `tracker-bench`

## Build & Run
```bash
pip install -e ".[dev]"         # Install with dev dependencies
tracker-bench --help            # CLI entry point
```

## Testing
```bash
# On this machine, disable conflicting env plugins:
python3 -m pytest tests/ -v -p no:hailo_db -p no:bisect_agent

# Standard (CI):
pytest tests/ -v
```

## Linting
```bash
ruff check tracker_bench/ tests/
ruff check --fix tracker_bench/ tests/
```

## Key Conventions
- **BBox format**: `[x, y, w, h]` everywhere (converted to xyxy internally for IoU calc)
- **Config**: Pydantic v2 with `extra="forbid"` — unknown keys raise ValidationError
- **Registries**: Explicit registration at module bottom (datasets, trackers, detectors)
- **Trackers**: Must subclass `BaseSingleObjectTracker` (SOT) or `BaseMultiObjectTracker` (MOT)
- **Detectors**: Must subclass `BaseDetector`
- **Runner contract**: SOT runner never stops early — continues to end of tracklet even on failure

## CLI Flags (bench subcommand)
- `--preset ultra-fast|fast` — Quick-test presets (ultra-fast: MOT17-09-SDP only; fast: MOT17-09+MOT17-02, SDP)
- `--det-type DPM|FRCNN|SDP` — Filter MOT17 sequences by detector variant (avoids 3x redundant runs)
- `--trackers`, `--sequences`, `--mode`, `--config`, `--output` — Standard overrides

## Critical Files
- `tracker_bench/config/schema.py` — Pydantic config models, `load_config()`, `merge_configs()`
- `tracker_bench/trackers/base_sot.py` — SOT tracker ABC
- `tracker_bench/evaluation/runner_sot.py` — Core SOT evaluation loop
- `tracker_bench/evaluation/sot_metrics.py` — IoU, success/precision curves, `compute_sot_metrics()`
- `tracker_bench/evaluation/results_schema.py` — `ResultsBundle` and all metric models
- `tracker_bench/datasets/verify.py` — Dataset integrity verification (`verify` subcommand)
- `tests/conftest.py` — Shared fixtures (`synthetic_frame`, `synthetic_sequence`)

## Project Layout
```
tracker_bench/
  __init__.py              # __version__ = "0.1.0"
  cli/main.py, args.py     # argparse with 8 subcommands
  config/schema.py          # BenchConfig + nested models
  config/*.yaml             # 4 YAML presets
  datasets/motchallenge.py  # MOT17 reader + GT parser
  datasets/downloader.py    # Download + SHA256 verify
  datasets/cache.py         # ~/.cache/tracker_bench/
  datasets/registry.py      # DatasetRegistry (mot17 registered)
  datasets/verify.py        # Dataset integrity verification
  trackers/base_sot.py      # BaseSingleObjectTracker ABC
  trackers/base_mot.py      # BaseMultiObjectTracker ABC
  trackers/opencv_legacy.py # CSRT, KCF, MOSSE, MedianFlow, MIL
  trackers/registry.py      # TrackerRegistry (5 SOT registered)
  trackers/examples/        # StaticTracker, NullMOTTracker
  detectors/base_detector.py # BaseDetector ABC + Detection dataclass
  detectors/yolov8_onnx.py  # YOLOv8 ONNX (letterbox, NMS, CUDA/CPU)
  detectors/registry.py     # DetectorRegistry (yolov8 registered)
  evaluation/runner_sot.py  # SOT evaluation loop
  evaluation/runner_mot.py  # MOT evaluation loop
  evaluation/sot_metrics.py # IoU, success/precision curves, AUC
  evaluation/aggregations.py # Weighted mean across levels
  evaluation/reports.py     # CSV, JSON, Markdown
  evaluation/plots.py       # matplotlib success/precision curves
  evaluation/results_schema.py # ResultsBundle, SOTMetrics, MOTMetrics
  evaluation/mot_metrics/   # TrackEval wrapper, MOTChallenge formatters
  debug/interactive.py      # ROI selection, overlay, hotkeys
  debug/recorder.py         # Video + CSV export
tests/                      # 100 tests across 15 files
```

## Known Remaining Work
- ~10 E501 lint issues (line length)
- `test_trackeval_smoke.py` is placeholder
- Integration test not yet written
- Consistency metrics (IDF1/IDSW/Frag/TCS via motmetrics) not wired into SOT runner
