"""Command-line interface: ``stroke eda | train | all``."""

import argparse
import logging
import sys
from collections.abc import Sequence

from stroke.clean import clean
from stroke.data import DataLoadError, load_raw
from stroke.eda import run_eda
from stroke.model import run_training

logger = logging.getLogger("stroke")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(prog="stroke", description=__doc__)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity (default: INFO)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("eda", help="write the EDA summary and figures to reports/")
    sub.add_parser("train", help="cross-validate models and write metrics to reports/")
    sub.add_parser("all", help="run eda then train")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        df = clean(load_raw())
    except DataLoadError as exc:
        logger.error("%s", exc)
        return 1
    if args.command in ("eda", "all"):
        run_eda(df)
    if args.command in ("train", "all"):
        run_training(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
