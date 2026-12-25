"""Week 2 Stub 3: Drive/local atomic checkpointing & SQLite epoch logger."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any, Mapping


EPOCH_LOGS_SCHEMA = """
CREATE TABLE IF NOT EXISTS epoch_logs (
    run_id TEXT NOT NULL,
    config TEXT NOT NULL,
    dataset TEXT NOT NULL,
    seed INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    train_loss REAL,
    val_pr_auc REAL,
    val_recall_at_1pct REAL,
    elapsed_sec REAL,
    peak_vram_mb REAL,
    PRIMARY KEY (run_id, epoch)
);
"""


def init_metrics_db(db_path: str | Path) -> Path:
    """Create the SQLite metrics database and ``epoch_logs`` table if missing."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(EPOCH_LOGS_SCHEMA)
        conn.commit()
    return path


def log_epoch_metric(
    db_path: str | Path,
    *,
    run_id: str,
    config: str,
    dataset: str,
    seed: int,
    epoch: int,
    train_loss: float,
    val_pr_auc: float,
    val_recall_at_1pct: float,
    elapsed_sec: float,
    peak_vram_mb: float = 0.0,
) -> None:
    """Insert or replace one epoch record atomically in SQLite."""
    init_metrics_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO epoch_logs (
                run_id, config, dataset, seed, epoch,
                train_loss, val_pr_auc, val_recall_at_1pct,
                elapsed_sec, peak_vram_mb
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                config,
                dataset,
                int(seed),
                int(epoch),
                float(train_loss),
                float(val_pr_auc),
                float(val_recall_at_1pct),
                float(elapsed_sec),
                float(peak_vram_mb),
            ),
        )
        conn.commit()


def fetch_run_epochs(db_path: str | Path, run_id: str) -> list[dict[str, Any]]:
    """Return logged epochs for ``run_id`` ordered by epoch ascending."""
    init_metrics_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM epoch_logs WHERE run_id = ? ORDER BY epoch ASC",
            (run_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def save_atomic_checkpoint(
    path: str | Path,
    payload: Mapping[str, Any],
) -> Path:
    """Atomically save a PyTorch checkpoint (write temp file, then ``os.replace``)."""
    raise NotImplementedError(
        "Implement save_atomic_checkpoint using torch.save to a .tmp file and os.replace."
    )


def load_checkpoint(
    path: str | Path,
    map_location: str = "cpu",
) -> dict[str, Any] | None:
    """Load an existing checkpoint dict, or return ``None`` if the file does not exist."""
    raise NotImplementedError("Implement load_checkpoint using torch.load.")
