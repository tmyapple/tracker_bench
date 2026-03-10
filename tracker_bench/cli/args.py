"""Argument definitions for CLI subcommands."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="tracker-bench",
        description="Benchmarking tool for OpenCV trackers on MOT17",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0")

    sub = parser.add_subparsers(dest="command")

    # download
    dl = sub.add_parser("download", help="Download dataset")
    dl.add_argument("--dataset", default="mot17", help="Dataset name")
    dl.add_argument("--root", default=None, help="Download destination")

    # list-datasets
    sub.add_parser("list-datasets", help="List available datasets")

    # list-trackers
    sub.add_parser("list-trackers", help="List available trackers")

    # bench
    bench = sub.add_parser("bench", help="Run benchmark")
    bench.add_argument("--config", default=None, help="Path to YAML config")
    bench.add_argument("--dataset", default="mot17", help="Dataset name")
    bench.add_argument("--mode", default="sot", choices=["sot", "mot"], help="Benchmark mode")
    bench.add_argument("--trackers", nargs="+", default=None, help="Tracker names")
    bench.add_argument("--sequences", nargs="+", default=None, help="Sequence subset")
    bench.add_argument(
        "--det-type", default=None, choices=["DPM", "FRCNN", "SDP"],
        help="Filter MOT17 sequences by detector type (avoids redundant runs in SOT mode)",
    )
    bench.add_argument(
        "--preset", default=None, choices=["ultra-fast", "fast"],
        help="Quick-test preset: ultra-fast (MOT17-09, 1 det), fast (MOT17-09+MOT17-02, 1 det)",
    )
    bench.add_argument("--output", default="outputs", help="Output directory")
    bench.add_argument("--detector", default=None, help="Detector name for inline detection")
    bench.add_argument("--model", default=None, help="Detector model path")
    bench.add_argument("--det-dir", default=None, help="Precomputed detections directory")
    bench.add_argument("--metrics", default="all", help="Metric groups: sot|consistency|mot|all")

    # debug
    debug = sub.add_parser("debug", help="Debug/interactive mode")
    debug.add_argument("--sequence", required=True, help="Sequence ID")
    debug.add_argument("--tracker", default="csrt", help="Tracker name")
    debug.add_argument("--dataset", default="mot17", help="Dataset name")
    debug.add_argument("--roi", default=None, help="ROI as x,y,w,h")
    debug.add_argument("--roi-file", default=None, help="Path to ROI JSON file")
    debug.add_argument("--record", action="store_true", help="Record overlay video")
    debug.add_argument("--output", default="outputs/debug", help="Debug output directory")

    # detect
    detect = sub.add_parser("detect", help="Run offline detection")
    detect.add_argument("--dataset", default="mot17", help="Dataset name")
    detect.add_argument("--detector", default="yolov8", help="Detector name")
    detect.add_argument("--model", required=True, help="Model file path")
    detect.add_argument("--output", default="dets", help="Output directory for det.txt files")
    detect.add_argument("--sequences", nargs="+", default=None, help="Sequence subset")
    detect.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    detect.add_argument("--classes", nargs="+", type=int, default=[0], help="Class IDs to keep")

    # verify
    verify = sub.add_parser("verify", help="Verify dataset integrity")
    verify.add_argument("--dataset", default="mot17", help="Dataset name")
    verify.add_argument("--root", default=None, help="Dataset root (overrides resolved default)")
    verify.add_argument("--split", default="train", help="Dataset split to verify")

    # report
    report = sub.add_parser("report", help="Generate reports from saved results")
    report.add_argument("--results", required=True, help="Path to results JSON")
    report.add_argument("--format", nargs="+", default=["csv", "json", "markdown"], help="Output formats")
    report.add_argument("--output", default="outputs", help="Output directory")
    report.add_argument("--metrics", default="all", help="Metric groups: sot|consistency|mot|all")

    return parser
