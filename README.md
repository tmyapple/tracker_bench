# tracker-bench

Benchmarking tool for OpenCV trackers evaluated on the [MOT17](https://motchallenge.net/data/MOT17/) dataset. Supports single-object tracking (SOT) mode, multi-object tracking (MOT) mode, interactive debug visualization, and offline YOLOv8 ONNX detection.

## Table of Contents

- [Features](#features)
- [Environment Setup](#environment-setup)
- [Dataset Preparation](#dataset-preparation)
- [Running Evaluation](#running-evaluation)
  - [SOT Benchmarks](#sot-benchmarks)
  - [MOT Benchmarks](#mot-benchmarks)
  - [Offline Detection](#offline-detection)
  - [Debug / Interactive Mode](#debug--interactive-mode)
  - [Verify Dataset](#verify-dataset)
  - [Regenerate Reports](#regenerate-reports)
- [Configuration](#configuration)
- [Output Artifacts](#output-artifacts)
- [Built-in Trackers](#built-in-trackers)
- [Writing a Custom Tracker](#writing-a-custom-tracker)
- [Leaderboard](#leaderboard)
- [Tests](#tests)
- [Project Structure](#project-structure)

## Features

- **5 OpenCV SOT trackers**: CSRT, KCF, MOSSE, MedianFlow, MIL
- **SOT metrics**: IoU, success/precision curves, AUC, Success@0.5/0.75, Precision@10/20px, failure count, FPS/latency stats
- **MOT metrics** via TrackEval: HOTA, IDF1, MOTA, MOTP, DetA, AssA, FP, FN, IDSW
- **YOLOv8 ONNX detector** with letterbox preprocessing, custom NMS, CUDA/CPU fallback
- **Reports**: CSV summary, per-sequence CSV, JSON, Markdown leaderboard tables
- **Plots**: matplotlib success/precision curves with multi-tracker overlay
- **Debug mode**: interactive overlay with hotkeys, ROI selection, video recording
- **Config system**: Pydantic v2 strict validation, YAML presets, CLI overrides

## Environment Setup

### Prerequisites

- Python 3.12 or higher
- pip (or your preferred package manager)

### Installation

```bash
# Clone the repository
git clone <repo-url> tracking_evaluation
cd tracking_evaluation

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install the package with development dependencies
pip install -e ".[dev]"
```

This installs the `tracker-bench` CLI command and all dependencies:

| Package | Purpose |
|---|---|
| `opencv-contrib-python>=4.8` | OpenCV with legacy tracker support (`cv2.legacy`) |
| `numpy>=1.24` | Array operations |
| `pydantic>=2.0` | Config validation |
| `pyyaml>=6.0` | YAML config parsing |
| `tqdm>=4.65` | Progress bars |
| `matplotlib>=3.7` | Plotting success/precision curves |
| `torch>=2.0` | Tensor operations |
| `onnxruntime>=1.15` | YOLOv8 ONNX inference |
| `trackeval>=0.1` | MOT evaluation metrics |
| `motmetrics>=1.2` | MOT metrics computation |

### Verify Installation

```bash
tracker-bench --version
tracker-bench list-trackers
tracker-bench list-datasets
```

## Dataset Preparation

### Automatic Download

The CLI can download MOT17 automatically with SHA256 verification:

```bash
tracker-bench download --dataset mot17
```

By default, the dataset is cached in `~/.cache/tracker_bench/mot17/`. To specify a custom location:

```bash
tracker-bench download --dataset mot17 --root /path/to/datasets/mot17
```

After a successful download, the path is automatically saved to `~/.config/tracker_bench/settings.json` so all subsequent commands (`bench`, `detect`, `debug`) use it without needing extra flags.

### Dataset Root Resolution

The dataset root is resolved with three-tier priority:

| Priority | Source | Example |
|---|---|---|
| 1 (highest) | `TRACKER_BENCH_DATA_ROOT` env var | `export TRACKER_BENCH_DATA_ROOT=/data/mot17` |
| 2 | Persisted settings (`~/.config/tracker_bench/settings.json`) | Auto-saved after `tracker-bench download` |
| 3 (default) | `~/.cache/tracker_bench/mot17` | Built-in fallback |

For example, to point all commands at an existing dataset without downloading:

```bash
# Option A: environment variable (session-scoped or add to ~/.bashrc)
export TRACKER_BENCH_DATA_ROOT=/data/mot17

# Option B: manually write the settings file
mkdir -p ~/.config/tracker_bench
echo '{"data_root": "/data/mot17"}' > ~/.config/tracker_bench/settings.json
```

Any YAML config that explicitly sets `dataset.root` or a CLI `--config` override will still take precedence over these defaults.

### Manual Setup

If you already have MOT17 or prefer manual download:

1. Download from [MOTChallenge](https://motchallenge.net/data/MOT17/)
2. Extract so the directory structure is:

```
/path/to/mot17/
  train/
    MOT17-02-DPM/
      img1/
        000001.jpg
        000002.jpg
        ...
      gt/
        gt.txt
      seqinfo.ini
    MOT17-02-FRCNN/
    MOT17-02-SDP/
    MOT17-04-DPM/
    ...
  test/
    ...
```

Each sequence contains:
- `img1/` — Frame images (6-digit zero-padded JPEG)
- `gt/gt.txt` — Ground truth annotations: `frame,id,x,y,w,h,conf,class,visibility`
- `seqinfo.ini` — Sequence metadata (name, length, resolution, frame rate)

### Dataset Structure Note

MOT17 provides three detector variants per sequence (DPM, FRCNN, SDP). The tool auto-selects the best variant by IoU matching against ground truth when running SOT benchmarks.

## Running Evaluation

### SOT Benchmarks

Run single-object tracking evaluation across all sequences with CSRT:

```bash
tracker-bench bench --mode sot --trackers csrt
```

Evaluate multiple trackers:

```bash
tracker-bench bench --mode sot --trackers csrt kcf mosse medianflow mil
```

Use a preset config for full MOT17 SOT evaluation:

```bash
tracker-bench bench --config tracker_bench/config/mot17_sot.yaml
```

Run on specific sequences only:

```bash
tracker-bench bench --mode sot --trackers csrt --sequences MOT17-02-DPM MOT17-04-DPM
```

Use a quick-test preset to evaluate on a small subset of sequences:

```bash
# ultra-fast: 1 sequence (MOT17-09-SDP), great for smoke tests
tracker-bench bench --mode sot --trackers csrt --preset ultra-fast

# fast: 2 sequences (MOT17-09 + MOT17-02, SDP detector variant)
tracker-bench bench --mode sot --trackers csrt --preset fast
```

Filter by MOT17 detector type to avoid redundant runs (each sequence has DPM, FRCNN, SDP variants):

```bash
# Run only the SDP detector variant for each base sequence
tracker-bench bench --mode sot --trackers csrt --det-type SDP
```

Specify a custom output directory:

```bash
tracker-bench bench --mode sot --trackers csrt --output outputs/my_run
```

The SOT runner:
1. Iterates over all sequences and extracts tracklets (filtered by `min_tracklet_length` and `min_visibility`)
2. Initializes the tracker on the first ground-truth frame
3. Runs `update()` on every subsequent frame (never stops early, even on failure)
4. Records per-frame IoU, center error, elapsed time, and lost/found status
5. Aggregates metrics across tracklets and sequences

### MOT Benchmarks

Run multi-object tracking evaluation:

```bash
tracker-bench bench --mode mot --config tracker_bench/config/mot17_mot.yaml
```

MOT evaluation uses TrackEval to compute HOTA, IDF1, MOTA, MOTP, and related metrics.

### Offline Detection

Generate detections using YOLOv8 ONNX for all sequences:

```bash
tracker-bench detect --model /path/to/yolov8n.onnx --output dets/
```

Filter by confidence and class:

```bash
tracker-bench detect \
    --model /path/to/yolov8n.onnx \
    --conf 0.5 \
    --classes 0 \
    --sequences MOT17-02-DPM MOT17-04-DPM \
    --output dets/
```

This writes `det.txt` files per sequence in MOTChallenge format.

### Debug / Interactive Mode

Launch interactive tracking visualization on a specific sequence:

```bash
tracker-bench debug --sequence MOT17-02-DPM --tracker csrt
```

With video recording and custom ROI:

```bash
tracker-bench debug \
    --sequence MOT17-02-DPM \
    --tracker csrt \
    --roi 100,200,80,60 \
    --record \
    --output outputs/debug
```

ROI can also be loaded from a JSON file:

```bash
tracker-bench debug --sequence MOT17-02-DPM --roi-file roi.json
```

**Hotkeys** during debug mode:
| Key | Action |
|---|---|
| `Space` | Pause / Resume |
| `n` | Step one frame (when paused) |
| `q` | Quit |
| `o` | Toggle overlay display |

The overlay shows ground-truth and prediction bounding boxes plus on-screen stats (FPS, IoU, center error, failure count).

### Verify Dataset

Check that the downloaded MOT17 dataset is complete and well-formed:

```bash
tracker-bench verify
```

Verify a specific root or split:

```bash
tracker-bench verify --root /path/to/mot17 --split train
```

The command checks directory structure, expected sequences (21 for train), frame counts, GT parseability, and image resolution consistency. Exit code is 0 if everything is OK, 1 if issues are found.

### Regenerate Reports

Regenerate reports from a previously saved results JSON:

```bash
tracker-bench report --results outputs/results.json --format csv json markdown
```

Filter to specific metric groups:

```bash
tracker-bench report --results outputs/results.json --metrics sot
```

## Configuration

### YAML Config Files

Four presets are provided in `tracker_bench/config/`:

| Preset | Description |
|---|---|
| `default.yaml` | Default configuration |
| `mot17_sot.yaml` | SOT evaluation on all 5 trackers across MOT17 train |
| `mot17_mot.yaml` | MOT evaluation on MOT17 train |
| `debug.yaml` | Debug mode with CSRT, video recording enabled |

### Config Structure

```yaml
mode: sot                  # sot or mot

dataset:
  name: mot17
  root: ~/.cache/tracker_bench/mot17
  split: train
  sequences: []            # empty = all sequences
  min_tracklet_length: 60  # minimum tracklet frames for SOT
  min_visibility: 0.5      # minimum GT visibility threshold

tracker:
  names:
    - csrt
    - kcf
  params: {}               # per-tracker parameter overrides

detector:
  name: yolov8
  model_path: null
  confidence: 0.5
  nms_threshold: 0.45
  classes: [0]             # COCO person class
  device: cpu

debug:
  enabled: false
  display: true
  record_video: false
  output_dir: outputs/debug
  roi: null                # [x, y, w, h] or null for GUI selection

output:
  dir: outputs
  formats: [csv, json, markdown]
  plots: true
  metrics: all             # sot | consistency | mot | all
```

### CLI Overrides

CLI arguments override config file values. For example:

```bash
tracker-bench bench \
    --config tracker_bench/config/mot17_sot.yaml \
    --trackers csrt kcf \
    --sequences MOT17-02-DPM \
    --output outputs/quick_test
```

## Output Artifacts

After a benchmark run, the output directory contains:

```
outputs/
  summary.csv          -- One-row-per-tracker aggregate metrics
  per_sequence.csv     -- Per-sequence breakdown
  results.json         -- Full results (Pydantic model dump)
  leaderboard.md       -- Markdown table for documentation
  plots/
    success_curve.png  -- Success curve (IoU thresholds)
    precision_curve.png -- Precision curve (pixel thresholds)
```

Debug mode additionally produces:

```
outputs/debug/
  per_frame.csv        -- Per-frame bbox, IoU, center error
  overlay.avi          -- Recorded overlay video (if --record)
```

### SOT Metrics Explained

| Metric | Description |
|---|---|
| `mean_iou` | Average IoU across all frames |
| `success_auc` | Area Under the Success Curve (0 to 1) |
| `success_at_50` | Fraction of frames with IoU >= 0.5 |
| `success_at_75` | Fraction of frames with IoU >= 0.75 |
| `precision_at_20` | Fraction of frames with center error <= 20px |
| `precision_at_10` | Fraction of frames with center error <= 10px |
| `failure_count` | Number of frames with IoU < 0.1 |
| `fps` | Tracking speed (frames per second) |
| `latency_mean_ms` | Mean update latency in milliseconds |
| `latency_p50_ms` | Median update latency |
| `latency_p95_ms` | 95th percentile latency |

## Built-in Trackers

| Tracker | Type | Description |
|---|---|---|
| `csrt` | SOT | Discriminative Correlation Filter with Channel and Spatial Reliability |
| `kcf` | SOT | Kernelized Correlation Filters |
| `mosse` | SOT | Minimum Output Sum of Squared Error |
| `medianflow` | SOT | Median Flow tracker |
| `mil` | SOT | Multiple Instance Learning tracker |

All SOT trackers require `opencv-contrib-python>=4.8` for `cv2.legacy` support.

## Writing a Custom Tracker

### SOT Tracker

Create a new file and subclass `BaseSingleObjectTracker`:

```python
from tracker_bench.trackers.base_sot import BaseSingleObjectTracker
from tracker_bench.trackers.registry import TrackerRegistry
import numpy as np

class MyTracker(BaseSingleObjectTracker):
    def __init__(self):
        self._state = None

    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        # init_box is [x, y, w, h]
        self._state = list(init_box)

    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        # Return (success, [x, y, w, h])
        if self._state is None:
            return False, [0.0, 0.0, 0.0, 0.0]
        # Your tracking logic here
        return True, self._state

    def reset(self) -> None:
        self._state = None

    @property
    def name(self) -> str:
        return "my_tracker"

# Register so the CLI can find it
TrackerRegistry.register("my_tracker", MyTracker)
```

Then run:

```bash
tracker-bench bench --mode sot --trackers my_tracker
```

See `tracker_bench/trackers/examples/my_custom_sot_tracker.py` for a complete template.

### MOT Tracker

Subclass `BaseMultiObjectTracker` and implement `initialize()`, `update()`, and `finalize()`. See `tracker_bench/trackers/examples/my_custom_mot_tracker.py` for a template.

## Leaderboard

SOT benchmark results on MOT17 train split, ranked by Success AUC:

| Rank | Tracker | Seqs | Tracklets | Mean IoU | Success AUC | S@0.5 | S@0.75 | Prec@20 | Prec@10 | Failures | FPS |
|------|---------|------|-----------|----------|-------------|-------|--------|---------|---------|----------|-----|
| 1 | **CSRT** | 21 | 1128 | 0.570 | 0.572 | 0.678 | 0.415 | 0.715 | 0.567 | 72,870 | 38.7 |
| 2 | **KCF** | 21 | 1128 | 0.526 | 0.536 | 0.572 | 0.456 | 0.760 | 0.650 | 130,986 | 38.3 |
| 3 | **MedianFlow** | 21 | 1128 | 0.510 | 0.515 | 0.546 | 0.419 | 0.656 | 0.574 | 113,052 | 100.3 |
| 4 | **MIL** * | 1 | 28 | 0.436 | 0.447 | 0.469 | 0.309 | 0.455 | 0.388 | 1,874 | 18.0 |
| 5 | **MOSSE** | 21 | 1128 | 0.331 | 0.352 | 0.381 | 0.273 | 0.684 | 0.560 | 203,916 | 1491.5 |

\* MIL was tested with the `ultra-fast` preset (MOT17-09-SDP only, 28 tracklets). All other trackers ran on the full 21-sequence train split (1128 tracklets).

**Key observations:**
- **Best overall accuracy**: CSRT (AUC 0.572)
- **Most precise (Prec@20)**: KCF (0.760)
- **Fewest failures**: CSRT (72,870)
- **Fastest**: MOSSE (1491 FPS, 0.3ms median latency)

## Tests

Run the full test suite:

```bash
pytest tests/ -v
```

With coverage:

```bash
pytest tests/ -v --cov=tracker_bench --cov-report=term-missing
```

Run specific test modules:

```bash
pytest tests/test_iou.py tests/test_sot_metrics.py -v
```

Lint:

```bash
ruff check tracker_bench/ tests/
```

The test suite includes 100 tests across 15 files covering config validation, GT parsing, tracker interfaces, SOT runner, IoU/metrics computation, aggregations, reports, compliance, detectors, MOT formatters, debug recording, dataset verification, and settings persistence.

## Project Structure

```
tracker_bench/
  __init__.py
  cli/
    main.py              -- CLI entry point and subcommand handlers
    args.py              -- argparse argument definitions
  config/
    schema.py            -- Pydantic v2 config models (BenchConfig, etc.)
    default.yaml         -- Default preset
    mot17_sot.yaml       -- SOT evaluation preset
    mot17_mot.yaml       -- MOT evaluation preset
    debug.yaml           -- Debug mode preset
  datasets/
    motchallenge.py      -- MOT17 reader, GT parser, tracklet extraction
    downloader.py        -- Dataset downloader with SHA256 verification
    cache.py             -- Cache directory management
    registry.py          -- Dataset registry
    verify.py            -- Dataset integrity verification
  trackers/
    base_sot.py          -- BaseSingleObjectTracker ABC
    base_mot.py          -- BaseMultiObjectTracker ABC
    opencv_legacy.py     -- OpenCV legacy tracker wrappers (CSRT, KCF, etc.)
    registry.py          -- Tracker registry
    examples/            -- Custom tracker templates
  detectors/
    base_detector.py     -- BaseDetector ABC, Detection dataclass
    yolov8_onnx.py       -- YOLOv8 ONNX detector implementation
    registry.py          -- Detector registry
  evaluation/
    sot_metrics.py       -- IoU, center error, success/precision curves
    runner_sot.py        -- SOT evaluation runner
    runner_mot.py        -- MOT evaluation runner
    aggregations.py      -- Weighted metric aggregation
    results_schema.py    -- Pydantic result models
    reports.py           -- CSV, JSON, Markdown report generation
    plots.py             -- matplotlib success/precision curve plots
    mot_metrics/
      formatters.py      -- MOTChallenge format I/O
      trackeval_wrapper.py -- TrackEval integration
  debug/
    interactive.py       -- Interactive debug mode with overlay
    recorder.py          -- Video and CSV recording
tests/
  conftest.py            -- Shared fixtures (synthetic frames, configs)
  test_config.py         -- Config loading and validation
  test_mot_gt_parser.py  -- GT parsing and sequence listing
  test_tracker_interfaces.py -- ABC and wrapper tests
  test_runner_sot.py     -- SOT runner tests
  test_iou.py            -- IoU and center error tests
  test_sot_metrics.py    -- Success/precision curve tests
  test_aggregations.py   -- Aggregation and NaN handling tests
  test_reports.py        -- Report generation tests
  test_compliance.py     -- Interface compliance tests
  test_detector.py       -- Detector ABC and preprocessing tests
  test_mot_formatter.py  -- MOTChallenge format tests
  test_debug.py          -- Debug recorder tests
  test_settings.py       -- Settings persistence tests
  test_trackeval_smoke.py -- TrackEval integration placeholder
  test_verify.py         -- Dataset verification tests
```

## License

MIT
