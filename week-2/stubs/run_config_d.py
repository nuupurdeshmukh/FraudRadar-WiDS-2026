"""Week 2 Stub 4: Entrypoint for Config D (Vanilla Supervised TGN) across D1-D4.

Usage (once implemented):
    python week-2/stubs/run_config_d.py --dataset D1 --seed 42 --drive-dir ./artifacts/week2
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


SUPPORTED_DATASETS: tuple[str, ...] = ("D1", "D2", "D3", "D4")
DEFAULT_SEEDS: tuple[int, ...] = (42, 123)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FraudRadar Config D (Vanilla TGN).")
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="D1")
    parser.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--drive-dir", type=Path, default=Path("artifacts/week2"))
    parser.add_argument("--deterministic", action="store_true")
    return parser


def run_config_d(
    dataset: str,
    seed: int,
    *,
    epochs: int = 25,
    patience: int = 5,
    batch_size: int = 200,
    drive_dir: Path = Path("artifacts/week2"),
    deterministic: bool = False,
) -> dict[str, object]:
    """Train & validate Config D (Vanilla TGN) with Drive/SQLite checkpointing.

    Must NOT touch the locked 15% chronological test split.
    """
    raise NotImplementedError(
        "Wire Week 1 chronological splits + LeakageGuard with Week 2 TGN training "
        "and Drive/SQLite checkpoint resume."
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_config_d(
        args.dataset,
        args.seed,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        drive_dir=args.drive_dir,
        deterministic=args.deterministic,
    )


if __name__ == "__main__":
    main()
