# Implementation Plan: OpenCV Tracker Benchmarking Tool

## Context

Building a Python benchmarking tool for OpenCV trackers (and custom trackers/detectors) evaluated on MOT17. The repo (`tracking_evaluation`) is greenfield — only README.md, CLAUDE.md, and draft.md exist. The tool supports SOT-mode, MOT-mode, debug/interactive mode, and offline detection. All design decisions were gathered through detailed interview.

## Key Decisions Summary

| Decision | Choice |
|---|---|
| Python | 3.12+ |
| Build | pyproject.toml + pip |
| Schema/Validation | Pydantic v2 |
| CLI | argparse |
| Logging | stdlib logging |
| Progress | tqdm |
| Plots | matplotlib (required) |
| BBox format | [x, y, w, h] everywhere |
| Tracker registry | Explicit registration |
| Parallelism | Sequential only |
| Video output | OpenCV VideoWriter |
| Config validation | Strict Pydantic models |
| TrackEval | Required dependency |
| Consistency metrics | py-motmetrics |
| Detector | ONNX (onnxruntime) + torch for preprocessing |
| Model file | User provides yolov8m.onnx |
| CI | GitHub Actions |
| Test data | Synthetic (generated) |
| Package | `tracker_bench` / CLI: `tracker-bench` |

---

## Milestone A — Skeleton + MOT17 Reader

### A1: Project scaffolding
Create the full directory structure and `pyproject.toml`.

**Files to create:**
- `pyproject.toml` — PEP 621, entry point `tracker-bench = "tracker_bench.cli.main:main"`, dependencies: `opencv-contrib-python`, `numpy`, `pydantic>=2.0`, `pyyaml`, `tqdm`, `matplotlib`, `torch`, `onnxruntime-gpu`, `trackeval`, `py-motmetrics`, `requests`
- `requirements.txt` — generated from pyproject.toml for convenience
- `.gitignore` — Python template + `outputs/`, `*.onnx`, `__pycache__/`, `.cache/`
- `LICENSE` — MIT
- `tracker_bench/__init__.py`
- `tracker_bench/cli/__init__.py`, `main.py`, `args.py`
- `tracker_bench/config/__init__.py`, `default.yaml`, `mot17_sot.yaml`, `mot17_mot.yaml`, `debug.yaml`
- `tracker_bench/datasets/__init__.py`, `registry.py`, `motchallenge.py`, `downloader.py`, `cache.py`
- `tracker_bench/trackers/__init__.py`, `base_sot.py`, `base_mot.py`, `opencv_legacy.py`, `registry.py`, `examples/`
- `tracker_bench/detectors/__init__.py`, `base_detector.py`, `yolov8_onnx.py`, `registry.py`
- `tracker_bench/evaluation/__init__.py`, `sot_metrics.py`, `runner_sot.py`, `aggregations.py`, `plots.py`, `mot_metrics/`, `results_schema.py`, `reports.py`
- `tracker_bench/debug/__init__.py`, `interactive.py`, `recorder.py`
- `tests/` directory with `conftest.py`
- `.github/workflows/ci.yml`

### A2: Config system
- Pydantic models for config validation (strict — error on unknown keys)
- `BenchConfig`, `DatasetConfig`, `TrackerConfig`, `DetectorConfig`, `DebugConfig`
- YAML loading with Pydantic validation
- Config files: `default.yaml` (base), `mot17_sot.yaml`, `mot17_mot.yaml`, `debug.yaml`

### A3: MOT17 dataset reader
- `motchallenge.py`: Parse `gt/gt.txt` (frame, id, x, y, w, h, conf, class, visibility) and `seqinfo.ini`
- Auto-select best detector variant per sequence (compute IoU overlap between each variant's detections and GT, pick highest)
- Support loading custom `det.txt` files
- `list_sequences()` → list of `Sequence` objects
- `load_sequence(seq_id)` → frame iterator + GT data
- SOT tracklet generation: split GT by identity, filter by visibility >= 0.5, min length configurable (default 60)

### A4: Download system
- `downloader.py`: Auto-download MOT17 from known URL with fallback to manual instructions
- SHA256 checksum verification
- Cache dir: `~/.cache/tracker_bench/`
- `--root` for dataset destination
- Validate expected structure after extraction

### A5: CLI skeleton
- `main.py`: argparse with subcommands: `download`, `list-datasets`, `list-trackers`, `bench`, `debug`, `detect`, `report`
- `args.py`: argument definitions per subcommand

---

## Milestone B — OpenCV SOT Wrappers + Runner

### B1: SOT tracker interface
- `base_sot.py`: `BaseSingleObjectTracker` ABC
  - `initialize(frame: np.ndarray, init_box: list[float]) -> None`
  - `update(frame: np.ndarray) -> tuple[bool, list[float]]`
  - `reset() -> None`
  - `name: str` property
  - `params: dict` property

### B2: OpenCV legacy wrappers
- `opencv_legacy.py`: Wrappers for `cv2.legacy.TrackerCSRT`, `TrackerKCF`, `TrackerMOSSE`, `TrackerMedianFlow`, `TrackerMIL`
- Friendly error if `cv2.legacy` not available
- Register in `trackers/registry.py`

### B3: SOT evaluation runner
- `runner_sot.py`: Main SOT evaluation loop
  - Initialize tracker on first GT frame of tracklet
  - **Continue tracking to end of tracklet** even on failure (never stop early)
  - Mark frames as "lost" when `update()` returns `False` (IoU < threshold)
  - Allow re-acquisition: if tracker reports success again after being lost, mark as "found"
  - Record per-frame: bbox, ok flag, IoU, center error, timing (via `time.perf_counter`)
  - Support `--sequences` flag for subset selection

---

## Milestone C — SOT Metrics + Unified Reports

### C1: SOT localization metrics
- `sot_metrics.py`:
  - IoU computation (using [x,y,w,h] — convert to [x1,y1,x2,y2] internally for calc)
  - Center error (Euclidean distance between bbox centers)
  - Success curve + AUC (IoU thresholds 0..1 in steps of 0.05)
  - Success@0.5, Success@0.75
  - Precision@20px, Precision@10px
  - Mean IoU
  - Failure count (IoU < threshold)
  - FPS + latency stats (mean, p50, p95)

### C2: SOT consistency metrics (via py-motmetrics)
- Use `py-motmetrics` with single-identity SOT tracking as a 1-object MOT problem
  - IDF1 (identity consistency F1)
  - ID switches (IDSW)
  - Fragmentation (Frag)
  - Track Continuity Score (TCS) = longest_continuous_tracked_run / total_frames (custom, computed directly)

### C3: Aggregation
- `aggregations.py`: Per-frame → per-tracklet → per-sequence → per-dataset → global
- Handle missing data (lost frames) appropriately in aggregation

### C4: ResultsBundle schema
- `results_schema.py`: Pydantic models
  - `RunMeta`: versions, machine info, config hash, git commit
  - `TrackerMeta`: name, parameters
  - `DatasetMeta`: dataset name, split, sequences
  - `SOTMetrics`: all SOT metric fields
  - `ConsistencyMetrics`: IDF1, IDSW, Frag, TCS
  - `MOTMetrics`: HOTA, IDF1, MOTA, MOTP, DetA, AssA, FP, FN, IDSW
  - `ResultsBundle`: combines all above + artifacts paths

### C5: Reports
- `reports.py`: Generate from `ResultsBundle`
  - CSV summary (all metrics columns)
  - JSON (structured ResultsBundle)
  - Markdown leaderboard tables (SOT, CONSISTENCY, MOT metric groups)
  - Per-sequence CSV
  - `--metrics sot|consistency|mot|all` filtering
- `plots.py`: Success curve, precision curve (matplotlib)

### C6: Output artifacts
Each run saves to output dir:
- `config_resolved.yaml`
- `summary.csv`, `summary.json`
- `per_sequence.csv`
- `plots/*.png` (success curve, precision curve)

---

## Milestone D — Custom Tracker Plugin Story

### D1: Example SOT tracker
- `trackers/examples/my_custom_sot_tracker.py`: Template implementing `BaseSingleObjectTracker`

### D2: Example MOT tracker
- `trackers/examples/my_custom_mot_tracker.py`: Template implementing `BaseMultiObjectTracker`

### D3: Interface compliance tests
- Synthetic test sequence (moving rectangle on black background, generated in conftest.py)
- Tests: correct bbox shape, finite values, stable behavior under reset, consistent IDs (MOT)

---

## Milestone G — Detector Integration (NEW — from interview)

> Ordered before Milestone E since MOT-mode benefits from having detections available.

### G1: Detector interface
- `detectors/base_detector.py`: `BaseDetector` ABC
  - `initialize(config: dict) -> None`
  - `detect(frame: np.ndarray) -> list[Detection]`
  - `Detection`: `bbox: list[float]`, `score: float`, `class_id: int`

### G2: YOLOv8 ONNX detector
- `detectors/yolov8_onnx.py`:
  - Load user-provided `yolov8m.onnx` via onnxruntime `InferenceSession`
  - GPU support: `CUDAExecutionProvider` with `CPUExecutionProvider` fallback
  - **Preprocessing** (torch): letterbox resize to 640x640, BGR→RGB, normalize 0-1, HWC→CHW, to float32 tensor
  - **Postprocessing** (torch/numpy): decode raw ONNX output, apply NMS (custom implementation), rescale boxes to original image coords, convert to [x, y, w, h]
  - Smart class filtering: MOT17 defaults to person class (class 0), configurable per dataset
  - Configurable confidence threshold (default per dataset)

### G3: Offline detection CLI
- `tracker-bench detect --dataset mot17 --detector yolov8 --model path/to/yolov8m.onnx --output dets/ [--sequences MOT17-02 MOT17-04] [--conf 0.5] [--classes 0]`
- Writes `det.txt` per sequence in MOTChallenge format
- Progress bar via tqdm

### G4: Inline detection on bench
- `tracker-bench bench --detector yolov8 --model path/to/yolov8m.onnx ...`
- Runs detection + tracking in one pipeline
- Can also load precomputed `det.txt` via `--det-dir dets/`

### G5: Detection-to-GT IoU matching (SOT-mode with custom dets)
- When using custom detections in SOT-mode, match detections to GT boxes per frame using IoU >= 0.5
- Initialize SOT tracker from matched detection box instead of GT box

---

## Milestone E — MOT Metrics Integrated

### E1: MOT tracker interface
- `base_mot.py`: `BaseMultiObjectTracker` ABC
  - `initialize(sequence_meta: dict) -> None`
  - `update(frame: np.ndarray) -> list[Track]`
  - `Track`: `track_id: int`, `bbox: list[float]`, `score: float`, `cls: int`
  - `finalize() -> None`

### E2: MOTChallenge format export
- `evaluation/mot_metrics/formatters.py`: Convert tracker predictions to MOTChallenge result format (frame, id, x, y, w, h, score, class, visibility)

### E3: TrackEval wrapper
- `evaluation/mot_metrics/trackeval_wrapper.py`: Call TrackEval programmatically
  - Parse HOTA, IDF1, MOTA, MOTP, DetA, AssA, FP, FN, IDSW
  - Integrate results into `ResultsBundle.mot_metrics`

### E4: Unified report integration
- Report tables now include MOT metrics alongside SOT metrics
- `trackeval/*` raw outputs saved in output dir

---

## Milestone F — Debug/Interactive Mode

### F1: ROI selection
- GUI: `cv2.selectROI()` when display available
- Headless: `--roi x,y,w,h` or `--roi-file roi.json`

### F2: Debug runner
- Load sequence, init tracker from selected ROI
- Run tracker, overlay GT + prediction + stats on frame
- Export `overlay.mp4` via OpenCV VideoWriter (MJPEG/XVID)
- Export `per_frame.csv` with IoU, center error, ok flag, time

### F3: Debug UX (nice-to-have)
- Hotkeys: pause/resume (space), step (n), quit (q), toggle overlays (o)
- On-screen stats: FPS, IoU, error, failure count

---

## Cross-Cutting: CI

### GitHub Actions workflow (`.github/workflows/ci.yml`)
- Trigger: push + PR to master
- Python 3.12
- Steps: install deps, ruff lint, pytest (unit tests only — no dataset downloads)
- Synthetic test data only

---

## Dependencies (pyproject.toml)

**Required:**
- `opencv-contrib-python>=4.8`
- `numpy>=1.24`
- `pydantic>=2.0`
- `pyyaml>=6.0`
- `tqdm>=4.65`
- `matplotlib>=3.7`
- `torch>=2.0`
- `onnxruntime-gpu>=1.15` (falls back to CPU if no GPU)
- `trackeval>=0.1`
- `py-motmetrics>=0.1`
- `requests>=2.28`

**Dev:**
- `ruff`
- `pytest`
- `pytest-cov`

---

## Repository Layout

```
tracking_evaluation/
  README.md
  pyproject.toml
  requirements.txt
  LICENSE
  .gitignore
  pln.md
  draft.md
  CLAUDE.md

  tracker_bench/
    __init__.py

    cli/
      __init__.py
      main.py                 # entrypoint: bench, download, list, report, debug, detect
      args.py

    config/
      __init__.py
      schema.py               # Pydantic config models (strict validation)
      default.yaml
      mot17_sot.yaml
      mot17_mot.yaml
      debug.yaml

    datasets/
      __init__.py
      registry.py             # dataset plugins
      motchallenge.py         # MOT17 reader + GT parsing + best-detector selection
      downloader.py           # download, cache, checksum, extract
      cache.py

    trackers/
      __init__.py
      base_sot.py             # SOT tracker interface (ABC)
      base_mot.py             # MOT tracker interface (ABC)
      opencv_legacy.py        # wrappers around cv2.legacy trackers
      registry.py             # explicit tracker registration
      examples/
        my_custom_sot_tracker.py
        my_custom_mot_tracker.py

    detectors/
      __init__.py
      base_detector.py        # BaseDetector ABC
      yolov8_onnx.py          # YOLOv8 ONNX: torch preprocess + onnxruntime inference + custom NMS
      registry.py             # explicit detector registration

    evaluation/
      __init__.py

      # SOT
      sot_metrics.py          # IoU, success plot, precision plot, failures
      runner_sot.py           # run loop: continue to end, mark lost, allow re-acquisition
      aggregations.py         # per-tracklet, per-seq, per-dataset, global
      plots.py                # matplotlib: success curve, precision curve

      # MOT
      mot_metrics/
        __init__.py
        trackeval_wrapper.py  # run TrackEval programmatically
        formatters.py         # export predictions to MOTChallenge format
        schemas.py            # common result schemas for integrating MOT metrics

      # Unified results + reports
      results_schema.py       # ResultsBundle Pydantic models
      reports.py              # tables: csv, json, markdown; --metrics filtering

    debug/
      __init__.py
      interactive.py          # ROI selection, overlay, video export, hotkeys
      recorder.py             # write debug artifacts (mp4, logs, frames)

  outputs/
    (gitignored)

  scripts/
    download_mot17.py
    run_baselines.py

  tests/
    conftest.py               # synthetic test sequence generator
    test_iou.py
    test_mot_gt_parser.py
    test_tracker_interfaces.py
    test_trackeval_smoke.py
    test_detector.py

  .github/
    workflows/
      ci.yml
```

---

## Implementation Order

1. **Milestone A** — Scaffolding, config, MOT17 reader, downloader, CLI skeleton
2. **Milestone B** — SOT tracker interface, OpenCV wrappers, evaluation runner
3. **Milestone C** — Metrics, ResultsBundle, reports, plots
4. **Milestone D** — Custom tracker examples, compliance tests
5. **Milestone G** — Detector interface, YOLOv8 ONNX, offline detect command
6. **Milestone E** — MOT tracker interface, TrackEval integration, unified reports
7. **Milestone F** — Debug/interactive mode

---

## Verification

After each milestone:
1. **A**: `tracker-bench download --dataset mot17`, `tracker-bench list-datasets`, verify MOT17 GT parsing with unit tests
2. **B**: `tracker-bench bench --dataset mot17 --mode sot --trackers csrt kcf mosse` produces per-frame results
3. **C**: Above command now produces `summary.csv`, `summary.json`, markdown report, success/precision plots
4. **D**: Unit tests pass with synthetic data; example trackers run through the bench pipeline
5. **G**: `tracker-bench detect --dataset mot17 --detector yolov8 --model yolov8m.onnx` writes det.txt files; inline detection works
6. **E**: `tracker-bench bench --mode mot` produces TrackEval metrics in unified report
7. **F**: `tracker-bench debug --sequence MOT17-02-FRCNN --tracker csrt` opens GUI, produces overlay.mp4

End-to-end test: run full SOT + MOT benchmarks on MOT17, verify all output artifacts exist, metrics are reasonable, reports render correctly.
