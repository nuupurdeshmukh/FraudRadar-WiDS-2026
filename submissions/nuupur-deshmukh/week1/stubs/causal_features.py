"""Rolling graph features that only use events strictly before the current timestamp."""

from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np

WINDOWS_SEC: dict[str, int] = {
    "1h": 3_600,
    "24h": 86_400,
    "7d": 604_800,
}
NUM_INTERVALS = 20

FEATURE_NAMES = [
    "src_log_recency", "src_is_new", "dst_log_recency", "dst_is_new",
    "src_out_1h", "src_out_24h", "src_out_7d",
    "dst_in_1h", "dst_in_24h", "dst_in_7d",
    "src_in_1h", "src_in_24h", "src_in_7d",
    "dst_out_1h", "dst_out_24h", "dst_out_7d",
    "src_surge", "dst_surge",
    "src_burstiness", "dst_burstiness",
    "pair_count", "src_unique_dst_24h", "dst_unique_src_24h",
]


class RollingCounts:
    """How many events each node had in the last 1h, 24h and 7d."""

    def __init__(self):
        # one queue of timestamps per window
        self.queues = defaultdict(lambda: (deque(), deque(), deque()))

    def read(self, node, now):
        if node not in self.queues:
            return 0, 0, 0
        hour, day, week = self.queues[node]
        while hour and hour[0] < now - WINDOWS_SEC["1h"]:
            hour.popleft()
        while day and day[0] < now - WINDOWS_SEC["24h"]:
            day.popleft()
        while week and week[0] < now - WINDOWS_SEC["7d"]:
            week.popleft()
        return len(hour), len(day), len(week)

    def add(self, node, now):
        for queue in self.queues[node]:
            queue.append(now)


class UniquePartners:
    """How many different accounts each node dealt with in the last 24h."""

    def __init__(self):
        self.events = defaultdict(deque)
        self.counts = defaultdict(dict)

    def read(self, node, now):
        events = self.events.get(node)
        if events is None:
            return 0
        counts = self.counts[node]
        while events and events[0][0] < now - WINDOWS_SEC["24h"]:
            _, partner = events.popleft()
            counts[partner] -= 1
            if counts[partner] == 0:
                del counts[partner]
        return len(counts)

    def add(self, node, partner, now):
        self.events[node].append((now, partner))
        counts = self.counts[node]
        counts[partner] = counts.get(partner, 0) + 1


class Intervals:
    """Last seen time and the recent gaps between a node's events."""

    def __init__(self):
        self.last_seen = {}
        self.gaps = defaultdict(deque)
        self.gap_sum = defaultdict(int)
        self.gap_square_sum = defaultdict(int)

    def recency(self, node, now):
        last = self.last_seen.get(node)
        if last is None:
            return -1.0, 1.0
        return math.log1p(now - last), 0.0

    def burstiness(self, node):
        count = len(self.gaps.get(node, ()))
        if count < 2:
            return 0.0
        mean = self.gap_sum[node] / count
        variance = self.gap_square_sum[node] / count - mean * mean
        std = max(0.0, variance) ** 0.5
        return (std - mean) / (std + mean + 1e-9)

    def add(self, node, now):
        if node in self.last_seen:
            gap = now - self.last_seen[node]
            gaps = self.gaps[node]
            gaps.append(gap)
            self.gap_sum[node] += gap
            self.gap_square_sum[node] += gap * gap
            if len(gaps) > NUM_INTERVALS:
                old = gaps.popleft()
                self.gap_sum[node] -= old
                self.gap_square_sum[node] -= old * old
        self.last_seen[node] = now


def extract_causal_rolling_features(
    src: np.ndarray,
    dst: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    if np.any(np.diff(t) < 0):
        raise ValueError("t must be sorted")

    # plain Python ints are much faster than numpy scalars in a loop
    src, dst, t = np.asarray(src).tolist(), np.asarray(dst).tolist(), np.asarray(t).tolist()
    n = len(t)
    rows = []

    sent, received = RollingCounts(), RollingCounts()
    sent_to, received_from = UniquePartners(), UniquePartners()
    intervals = Intervals()
    pair_counts = defaultdict(int)

    start = 0
    while start < n:
        now = t[start]
        end = start
        while end < n and t[end] == now:
            end += 1

        # read first: every event at this second only sees earlier seconds
        for k in range(start, end):
            u, v = src[k], dst[k]
            src_out, dst_in = sent.read(u, now), received.read(v, now)
            rows.append((
                *intervals.recency(u, now), *intervals.recency(v, now),
                *src_out, *dst_in, *received.read(u, now), *sent.read(v, now),
                src_out[0] / (src_out[1] / 24 + 1), dst_in[0] / (dst_in[1] / 24 + 1),
                intervals.burstiness(u), intervals.burstiness(v),
                pair_counts.get((u, v), 0), sent_to.read(u, now), received_from.read(v, now),
            ))

        # then add the whole group to the history
        for k in range(start, end):
            u, v = src[k], dst[k]
            sent.add(u, now)
            received.add(v, now)
            sent_to.add(u, v, now)
            received_from.add(v, u, now)
            intervals.add(u, now)
            intervals.add(v, now)
            pair_counts[(u, v)] += 1
        start = end

    features = np.array(rows, dtype=np.float32).reshape(n, len(FEATURE_NAMES))
    count_columns = [i for i, name in enumerate(FEATURE_NAMES)
                     if name.endswith(("1h", "24h", "7d", "pair_count"))]
    features[:, count_columns] = np.log1p(features[:, count_columns])
    return features, list(FEATURE_NAMES)
