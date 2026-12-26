"""Command-line interface: ``stroke download | eda | train | all``."""

import argparse
import logging
import sys
from collections.abc import Sequence
from importlib.util import find_spec

from stroke.clean import clean
from stroke.data import DataLoadError, load_raw
from stroke.download import download_raw, verify_raw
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
    download = sub.add_parser("download", help="download and verify the Kaggle CSV into data/raw/")
    download.add_argument("--force", action="store_true", help="replace an existing CSV")
    sub.add_parser("eda", help="write the EDA summary and figures to reports/")
    train = sub.add_parser("train", help="cross-validate models and write metrics to reports/")
    train.add_argument("--track", action="store_true", help="also log the run to local MLflow")
    sub.add_parser("all", help="run eda then train")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    track = getattr(args, "track", False)  # only `train` has the option
    if track and find_spec("mlflow") is None:
        logger.error("MLflow isn't installed. Run `uv sync --extra tracking` first.")
        return 1
    try:
        if args.command == "download":
            download_raw(force=args.force)
            return 0
        df = clean(load_raw(verify_raw()))
    except DataLoadError as exc:
        logger.error("%s", exc)
        return 1
    if args.command in ("eda", "all"):
        run_eda(df)
    if args.command in ("train", "all"):
        run_training(df, track=track)
    return 0


if __name__ == "__main__":
    sys.exit(main())
