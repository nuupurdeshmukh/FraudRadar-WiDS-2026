"""Checks that catch time leakage, plus three planted leaks to test them on."""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from typing import Callable

import numpy as np
from scipy.sparse import csr_matrix

from stubs.splits_and_metrics import TemporalStream


class LeakageGuardError(AssertionError):
    """Raised when a pipeline breaks one of the causality rules."""


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)


class LeakageGuard:
    @staticmethod
    def check_split_monotonicity(
        train: TemporalStream,
        val: TemporalStream,
        test: TemporalStream,
    ) -> None:
        for name, split in (("train", train), ("val", val), ("test", test)):
            if split.num_events == 0:
                raise LeakageGuardError(f"{name} split is empty")
            if np.any(np.diff(split.t) < 0):
                raise LeakageGuardError(f"{name} split is not sorted by time")
        # strict time order also means no edge can be in two splits
        if train.t.max() >= val.t.min():
            raise LeakageGuardError("train overlaps val in time")
        if val.t.max() >= test.t.min():
            raise LeakageGuardError("val overlaps test in time")

    @staticmethod
    def check_pre_forward_timestamps(
        batch_src: np.ndarray,
        batch_dst: np.ndarray,
        batch_t: np.ndarray,
        node_last_update_t: np.ndarray,
        sampled_neighbor_eids: np.ndarray,
        sampled_neighbor_t: np.ndarray,
        batch_start_eid: int,
    ) -> None:
        batch_start_t = np.min(batch_t)
        nodes = np.union1d(batch_src, batch_dst)
        if np.any(node_last_update_t[nodes] > batch_start_t):
            raise LeakageGuardError("node memory was updated after the batch start time")
        if np.any(np.asarray(sampled_neighbor_eids) >= batch_start_eid):
            raise LeakageGuardError("sampled neighbors include edges from this batch or later")
        if np.any(np.asarray(sampled_neighbor_t) > batch_start_t):
            raise LeakageGuardError("sampled neighbors are newer than the batch start time")

    @staticmethod
    def check_future_perturbation_invariance(
        predict_stream_fn: Callable[[TemporalStream], np.ndarray],
        stream: TemporalStream,
        t_star: int,
        seed: int = 42,
    ) -> None:
        past = stream.t <= t_star
        future = ~past
        if not past.any() or not future.any():
            raise LeakageGuardError("t_star must leave events on both sides")

        rng = np.random.default_rng(seed)
        corrupted = stream.select(slice(None))
        num_future = int(future.sum())
        # a non-zero shift means every future dst really changes
        shift = rng.integers(1, max(2, stream.num_nodes), size=num_future)
        corrupted.dst[future] = (stream.dst[future] + shift) % stream.num_nodes
        noise = rng.standard_normal((num_future, stream.msg.shape[1]))
        corrupted.msg[future] = 10 * noise + 5
        # flipping labels too catches features built from future fraud labels
        corrupted.y[future] = 1 - stream.y[future]

        _set_seeds(seed)
        clean_preds = np.asarray(predict_stream_fn(stream.select(slice(None))))
        _set_seeds(seed)
        corrupted_preds = np.asarray(predict_stream_fn(corrupted))
        if not np.array_equal(clean_preds[past], corrupted_preds[past]):
            raise LeakageGuardError("past predictions changed when the future was scrambled")

    @staticmethod
    def check_shuffled_label_collapse(
        train_and_score_val_fn: Callable[[TemporalStream, TemporalStream, int], float],
        train: TemporalStream,
        val: TemporalStream,
        tolerance_multiplier: float = 3.0,
        seed: int = 42,
    ) -> float:
        shuffled = train.select(slice(None))
        shuffled.y = np.random.default_rng(seed).permutation(train.y)
        _set_seeds(seed)
        pr_auc = float(train_and_score_val_fn(shuffled, val, seed))

        base_rate = float(val.y.mean())
        limit = max(base_rate * tolerance_multiplier, base_rate + 0.02)
        if not pr_auc <= limit:
            raise LeakageGuardError(f"PR-AUC {pr_auc:.4f} with shuffled labels, limit {limit:.4f}")
        return pr_auc


def inject_trap_random_split(
    stream: TemporalStream,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[TemporalStream, TemporalStream, TemporalStream]:
    """Trap 1: split at random instead of by time."""
    n = stream.num_events
    order = np.random.default_rng(seed).permutation(n)
    val_start = int((1 - val_ratio - test_ratio) * n + 1e-9)
    test_start = int((1 - test_ratio) * n + 1e-9)
    # sort inside each part so the result still looks like a normal stream
    return (
        stream.select(np.sort(order[:val_start])),
        stream.select(np.sort(order[val_start:test_start])),
        stream.select(np.sort(order[test_start:])),
    )


def node_history_counters(
    src: np.ndarray,
    dst: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    update_first: bool,
) -> np.ndarray:
    """Event count, fraud count and fraud rate for src and dst.

    update_first=True is the leak. False is the correct version, reading before updating.
    """
    events = defaultdict(int)
    frauds = defaultdict(int)
    out = np.zeros((len(t), 6), dtype=np.float32)

    def update(start, end):
        for k in range(start, end):
            for node in (("src", src[k]), ("dst", dst[k])):
                events[node] += 1
                frauds[node] += y[k]

    start = 0
    while start < len(t):
        end = start
        while end < len(t) and t[end] == t[start]:
            end += 1
        if update_first:
            update(start, end)
        for k in range(start, end):
            u, v = ("src", src[k]), ("dst", dst[k])
            out[k] = (events[u], frauds[u], frauds[u] / max(1, events[u]),
                      events[v], frauds[v], frauds[v] / max(1, events[v]))
        if not update_first:
            update(start, end)
        start = end
    return out


def inject_trap_pre_update_features(
    src: np.ndarray,
    dst: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Trap 2: counters that already include the event being scored, and its label."""
    return node_history_counters(src, dst, t, y, update_first=True)


def _pagerank(src: np.ndarray, dst: np.ndarray, num_nodes: int, damping: float = 0.85) -> np.ndarray:
    out_degree = np.bincount(src, minlength=num_nodes)
    links = csr_matrix((1.0 / out_degree[src], (dst, src)), shape=(num_nodes, num_nodes))
    rank = np.full(num_nodes, 1.0 / num_nodes)
    for _ in range(50):
        dangling = rank[out_degree == 0].sum()
        rank = (1 - damping + damping * dangling) / num_nodes + damping * (links @ rank)
    return rank


def inject_trap_full_timeline_stats(stream: TemporalStream) -> np.ndarray:
    """Trap 3: degree, PageRank and fraud rate per node, computed over the whole stream."""
    n = stream.num_nodes
    src, dst = stream.src, stream.dst
    out_degree = np.bincount(src, minlength=n)
    in_degree = np.bincount(dst, minlength=n)
    src_fraud_rate = np.bincount(src, weights=stream.y, minlength=n) / np.maximum(1, out_degree)
    dst_fraud_rate = np.bincount(dst, weights=stream.y, minlength=n) / np.maximum(1, in_degree)
    rank = _pagerank(src, dst, n)
    return np.column_stack([
        out_degree[src], in_degree[dst], rank[src], rank[dst],
        src_fraud_rate[src], dst_fraud_rate[dst],
    ]).astype(np.float32)
