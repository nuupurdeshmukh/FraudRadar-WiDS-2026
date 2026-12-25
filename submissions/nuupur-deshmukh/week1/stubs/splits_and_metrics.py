"""Chronological splits, the test manifest and the fraud metrics."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score


@dataclass
class TemporalStream:
    """A stream of timestamped edges, sorted by time."""

    src: np.ndarray  # (E,) int64
    dst: np.ndarray  # (E,) int64
    t: np.ndarray  # (E,) int64, seconds
    msg: np.ndarray  # (E, D) float32
    y: np.ndarray  # (E,) int64, 0 or 1

    @property
    def num_events(self) -> int:
        return int(len(self.t))

    @property
    def num_nodes(self) -> int:
        if self.num_events == 0:
            return 0
        return int(max(self.src.max(), self.dst.max()) + 1)

    def slice_events(self, start: int, end: int) -> "TemporalStream":
        return self.select(slice(start, end))

    def select(self, index) -> "TemporalStream":
        return TemporalStream(
            src=self.src[index].copy(),
            dst=self.dst[index].copy(),
            t=self.t[index].copy(),
            msg=self.msg[index].copy(),
            y=self.y[index].copy(),
        )


def concat_streams(first: TemporalStream, second: TemporalStream) -> TemporalStream:
    return TemporalStream(
        src=np.concatenate([first.src, second.src]),
        dst=np.concatenate([first.dst, second.dst]),
        t=np.concatenate([first.t, second.t]),
        msg=np.concatenate([first.msg, second.msg]),
        y=np.concatenate([first.y, second.y]),
    )


def hash_stream(stream: TemporalStream) -> str:
    digest = hashlib.sha256()
    for column in (stream.src, stream.dst, stream.t, stream.y):
        # fixed dtype so the hash is the same on every machine
        digest.update(np.ascontiguousarray(column, dtype="<i8").tobytes())
    return digest.hexdigest()


def strict_chronological_split(
    stream: TemporalStream,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[TemporalStream, TemporalStream, TemporalStream, dict[str, Any]]:
    """Split by time into train, val and test, never cutting through a shared timestamp."""
    if np.any(np.diff(stream.t) < 0):
        stream = stream.select(np.argsort(stream.t, kind="stable"))

    n = stream.num_events
    t = stream.t
    if n == 0:
        raise ValueError("Cannot split an empty stream")

    # side="right" moves the cut past every event that shares the boundary timestamp
    raw_val = int((1 - val_ratio - test_ratio) * n + 1e-9)
    raw_test = int((1 - test_ratio) * n + 1e-9)
    val_start = int(np.searchsorted(t, t[raw_val], side="right"))
    test_start = int(np.searchsorted(t, t[raw_test], side="right"))
    if not 0 < val_start < test_start < n:
        raise ValueError("Too many tied timestamps to make three non-empty splits")

    train = stream.slice_events(0, val_start)
    val = stream.slice_events(val_start, test_start)
    test = stream.slice_events(test_start, n)

    manifest = {
        "num_events": n,
        "val_start_idx": val_start,
        "test_start_idx": test_start,
        "t_train_max": int(train.t.max()),
        "t_val_min": int(val.t.min()),
        "t_val_max": int(val.t.max()),
        "t_test_min": int(test.t.min()),
        "test_sha256": hash_stream(test),
        "seen_train_nodes": np.union1d(train.src, train.dst).tolist(),
    }
    return train, val, test, manifest


def verify_test_manifest(test_stream: TemporalStream, manifest: dict[str, Any]) -> None:
    if test_stream.num_events == 0:
        raise ValueError("Test stream is empty")
    if int(test_stream.t.min()) != manifest["t_test_min"]:
        raise ValueError("Test start time does not match the manifest")
    if hash_stream(test_stream) != manifest["test_sha256"]:
        raise ValueError("Test hash does not match the manifest")


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def compute_fraud_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    seen_train_nodes: set[int],
    top_alert_frac: float = 0.01,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    k = max(1, int(top_alert_frac * len(y_score)))
    top_alerts = np.argsort(-y_score, kind="stable")[:k]
    positives = y_true.sum()
    recall = float(y_true[top_alerts].sum() / positives) if positives else float("nan")

    seen_nodes = np.array(sorted(seen_train_nodes), dtype=np.int64)
    seen = np.isin(src, seen_nodes) & np.isin(dst, seen_nodes)

    return {
        "pr_auc": _average_precision(y_true, y_score),
        "recall_at_1pct": recall,
        "pr_auc_seen": _average_precision(y_true[seen], y_score[seen]),
        "pr_auc_unseen": _average_precision(y_true[~seen], y_score[~seen]),
    }
