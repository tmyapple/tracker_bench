"""Main CLI entrypoint for tracker-bench."""

from __future__ import annotations

import argparse
import sys

from tracker_bench.cli.args import build_parser


def cmd_download(args: argparse.Namespace) -> None:
    """Download dataset."""
    raise NotImplementedError


def cmd_list_datasets(args: argparse.Namespace) -> None:
    """List available datasets."""
    raise NotImplementedError


def cmd_list_trackers(args: argparse.Namespace) -> None:
    """List available trackers."""
    raise NotImplementedError


def cmd_bench(args: argparse.Namespace) -> None:
    """Run benchmark."""
    raise NotImplementedError


def cmd_debug(args: argparse.Namespace) -> None:
    """Run debug/interactive mode."""
    raise NotImplementedError


def cmd_detect(args: argparse.Namespace) -> None:
    """Run offline detection."""
    raise NotImplementedError


def cmd_report(args: argparse.Namespace) -> None:
    """Generate reports from saved results."""
    raise NotImplementedError


COMMANDS = {
    "download": cmd_download,
    "list-datasets": cmd_list_datasets,
    "list-trackers": cmd_list_trackers,
    "bench": cmd_bench,
    "debug": cmd_debug,
    "detect": cmd_detect,
    "report": cmd_report,
}


def main(argv: list[str] | None = None) -> None:
    """Main CLI entry point."""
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
