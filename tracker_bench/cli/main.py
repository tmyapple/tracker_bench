"""Main CLI entrypoint for tracker-bench."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tracker_bench.cli.args import build_parser

logger = logging.getLogger(__name__)


def cmd_download(args: argparse.Namespace) -> None:
    """Download dataset."""
    from tracker_bench.config.settings import save_data_root
    from tracker_bench.datasets.downloader import MOT17Downloader

    dest = Path(args.root) if args.root else None
    downloader = MOT17Downloader()
    try:
        path = downloader.download(dest=dest)
        save_data_root(path)
        print(f"Dataset downloaded to: {path}")
    except NotImplementedError:
        print("Download not yet implemented. Please download MOT17 manually from:")
        print("  https://motchallenge.net/data/MOT17/")


def cmd_list_datasets(args: argparse.Namespace) -> None:
    """List available datasets."""
    from tracker_bench.datasets.registry import DatasetRegistry

    datasets = DatasetRegistry.list()
    if not datasets:
        print("No datasets registered.")
        return
    print("Available datasets:")
    for name in datasets:
        print(f"  - {name}")


def cmd_list_trackers(args: argparse.Namespace) -> None:
    """List available trackers."""
    from tracker_bench.trackers.registry import TrackerRegistry

    trackers = TrackerRegistry.list()
    if not trackers:
        print("No trackers registered.")
        return
    print("Available trackers:")
    for name in trackers:
        kind = "SOT" if TrackerRegistry.is_sot(name) else "MOT"
        print(f"  - {name} ({kind})")


def cmd_bench(args: argparse.Namespace) -> None:
    """Run benchmark."""
    from tracker_bench.config.schema import BenchConfig, load_config, merge_configs

    if args.config:
        config = load_config(Path(args.config))
    else:
        config = BenchConfig()

    # Apply preset defaults before explicit overrides
    preset_sequences = None
    preset_det_type = None
    if args.preset == "ultra-fast":
        preset_sequences = ["MOT17-09"]
        preset_det_type = "SDP"
    elif args.preset == "fast":
        preset_sequences = ["MOT17-09", "MOT17-02"]
        preset_det_type = "SDP"

    overrides = {}
    if args.dataset:
        overrides.setdefault("dataset", {})["name"] = args.dataset
    if args.mode:
        overrides["mode"] = args.mode
    if args.trackers:
        overrides.setdefault("tracker", {})["names"] = args.trackers
    if args.sequences:
        overrides.setdefault("dataset", {})["sequences"] = args.sequences
    elif preset_sequences:
        overrides.setdefault("dataset", {})["sequences"] = preset_sequences
    if args.det_type:
        overrides.setdefault("dataset", {})["det_type"] = args.det_type
    elif preset_det_type:
        overrides.setdefault("dataset", {})["det_type"] = preset_det_type
    if args.output:
        overrides.setdefault("output", {})["dir"] = args.output
    if args.metrics:
        overrides.setdefault("output", {})["metrics"] = args.metrics

    if overrides:
        config = merge_configs(config, overrides)

    if config.mode == "sot":
        from tracker_bench.evaluation.runner_sot import SOTRunner
        runner = SOTRunner(config)
        results = runner.run()
    else:
        from tracker_bench.evaluation.runner_mot import MOTRunner
        runner = MOTRunner(config)
        results = runner.run()

    # Generate reports
    from tracker_bench.evaluation.plots import plot_precision_curve, plot_success_curve
    from tracker_bench.evaluation.reports import (
        generate_csv,
        generate_json,
        generate_markdown,
        generate_per_sequence_csv,
    )

    output_dir = Path(config.output.dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "csv" in config.output.formats:
        generate_csv(results, output_dir / "summary.csv")
        generate_per_sequence_csv(results, output_dir / "per_sequence.csv")
    if "json" in config.output.formats:
        generate_json(results, output_dir / "summary.json")
    if "markdown" in config.output.formats:
        generate_markdown(results, output_dir / "summary.md", metrics=config.output.metrics)

    if config.output.plots and results.sot_metrics and results.sot_metrics.success_curve:
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_success_curve(
            {config.tracker.names[0]: results.sot_metrics.success_curve},
            plots_dir / "success_curve.png",
        )
        plot_precision_curve(
            {config.tracker.names[0]: results.sot_metrics.precision_curve},
            plots_dir / "precision_curve.png",
        )

    print(f"Results saved to: {output_dir}")


def cmd_debug(args: argparse.Namespace) -> None:
    """Run debug/interactive mode."""
    from tracker_bench.debug.interactive import run_debug

    run_debug(
        sequence_id=args.sequence,
        tracker_name=args.tracker,
        dataset_name=args.dataset,
        roi_str=args.roi,
        roi_file=args.roi_file,
        record=args.record,
        output_dir=args.output,
    )


def cmd_detect(args: argparse.Namespace) -> None:
    """Run offline detection."""
    from tracker_bench.datasets.registry import DatasetRegistry
    from tracker_bench.detectors.registry import DetectorRegistry

    detector_cls = DetectorRegistry.get(args.detector)
    detector = detector_cls(model_path=Path(args.model))
    detector.initialize({
        "confidence": args.conf,
        "classes": args.classes,
    })

    from tracker_bench.config.settings import resolve_data_root

    dataset_cls = DatasetRegistry.get(args.dataset)
    dataset = dataset_cls(root=resolve_data_root())
    sequences = dataset.list_sequences()

    if args.sequences:
        sequences = [s for s in sequences if s.seq_id in args.sequences]

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    from tqdm import tqdm
    for seq in tqdm(sequences, desc="Detecting"):
        seq_data = dataset.load_sequence(seq.seq_id)
        det_lines = []
        for frame_id in range(1, seq.seq_length + 1):
            frame = dataset.get_frame(seq.seq_id, frame_id)
            detections = detector.detect(frame)
            for det in detections:
                x, y, w, h = det.bbox
                det_lines.append(
                    f"{frame_id},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},{det.score:.4f},{det.class_id},-1\n"
                )

        det_file = output_dir / seq.seq_id / "det" / "det.txt"
        det_file.parent.mkdir(parents=True, exist_ok=True)
        with open(det_file, "w") as f:
            f.writelines(det_lines)

    detector.shutdown()
    print(f"Detections saved to: {output_dir}")


def cmd_report(args: argparse.Namespace) -> None:
    """Generate reports from saved results."""
    import json as json_mod

    from tracker_bench.evaluation.reports import (
        generate_csv,
        generate_json,
        generate_markdown,
    )
    from tracker_bench.evaluation.results_schema import ResultsBundle

    with open(args.results) as f:
        data = json_mod.load(f)
    results = ResultsBundle(**data)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    formats = args.format
    if "csv" in formats:
        generate_csv(results, output_dir / "summary.csv")
    if "json" in formats:
        generate_json(results, output_dir / "summary.json")
    if "markdown" in formats:
        generate_markdown(results, output_dir / "summary.md", metrics=args.metrics)

    print(f"Reports saved to: {output_dir}")


def cmd_verify(args: argparse.Namespace) -> None:
    """Verify dataset integrity."""
    from tracker_bench.config.settings import resolve_data_root
    from tracker_bench.datasets.verify import verify_mot17

    root = Path(args.root) if args.root else resolve_data_root()
    report = verify_mot17(root, split=args.split)
    print(report.summary())
    sys.exit(0 if report.ok else 1)


COMMANDS = {
    "download": cmd_download,
    "list-datasets": cmd_list_datasets,
    "list-trackers": cmd_list_trackers,
    "bench": cmd_bench,
    "debug": cmd_debug,
    "detect": cmd_detect,
    "report": cmd_report,
    "verify": cmd_verify,
}


def main(argv: list[str] | None = None) -> None:
    """Main CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if not hasattr(args, "command") or args.command is None:
        parser.print_help()
        sys.exit(1)

    handler = COMMANDS.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    handler(args)


if __name__ == "__main__":
    main()
