"""D4: a synthetic payment stream with planted fraud rings."""

from __future__ import annotations

from typing import Any

import numpy as np

from stubs.splits_and_metrics import TemporalStream

DAY = 86_400
REPORT_LIMIT = 10_000.0
NUM_SIGNAL_COLUMNS = 8

# order: card, bank transfer, wallet, cash
BENIGN_CHANNELS = [0.45, 0.25, 0.22, 0.08]
FRAUD_CHANNELS_BEFORE = [0.15, 0.55, 0.15, 0.15]
FRAUD_CHANNELS_AFTER = [0.25, 0.15, 0.50, 0.10]


def _sample_benign_times(count: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
    # rejection sampling from the rate 1 + 0.5 * sin(2 * pi * t / day)
    accepted = np.empty(0, dtype=np.int64)
    while len(accepted) < count:
        candidates = rng.integers(0, horizon, size=2 * count)
        rate = 1 + 0.5 * np.sin(2 * np.pi * candidates / DAY)
        keep = rng.random(len(candidates)) * 1.5 < rate
        accepted = np.concatenate([accepted, candidates[keep]])
    return accepted[:count]


def _make_benign_edges(count, num_accounts, horizon, rng):
    send_weight = rng.lognormal(0, 1.2, num_accounts)
    receive_weight = rng.lognormal(0, 1.6, num_accounts)
    src = rng.choice(num_accounts, size=count, p=send_weight / send_weight.sum())
    dst = rng.choice(num_accounts, size=count, p=receive_weight / receive_weight.sum())
    t = _sample_benign_times(count, horizon, rng)

    # payroll style bursts, so a burst on its own does not prove fraud
    position = 0
    payroll_edges = int(0.03 * count)
    while position < payroll_edges:
        size = min(int(rng.integers(5, 16)), payroll_edges - position)
        burst = slice(position, position + size)
        src[burst] = rng.choice(num_accounts, p=send_weight / send_weight.sum())
        start = rng.integers(0, max(1, horizon - 900))
        t[burst] = start + rng.integers(0, 900, size=size)
        position += size

    # repair self-loops by moving to another random account
    loops = src == dst
    dst[loops] = (src[loops] + rng.integers(1, num_accounts, size=loops.sum())) % num_accounts
    return src, dst, t


def _make_ring_edges(target, num_accounts, horizon, shift_time, rng):
    num_fraudsters = max(20, int(0.03 * num_accounts))
    fraudsters = rng.choice(num_accounts, size=min(num_fraudsters, num_accounts), replace=False)
    # each fraudster works for about a week and then goes quiet
    active_length = min(7 * DAY, horizon)
    active_start = rng.uniform(-active_length / 2, horizon - active_length / 2, len(fraudsters))

    src, dst, t, amount, ring_ids = [], [], [], [], []
    ring = 0
    while target - len(src) >= 8:
        start = int(rng.integers(0, max(1, horizon - 900)))
        active = fraudsters[(active_start <= start) & (start < active_start + active_length)]
        if len(active) < 2:
            continue
        source, collector = rng.choice(active, size=2, replace=False)

        num_mules = min(int(rng.integers(4, 9)), (target - len(src)) // 2)
        # about half of the mules are other active fraudsters when there are enough of them
        known = np.setdiff1d(active, [source, collector])
        known = rng.choice(known, size=min(num_mules // 2, len(known)), replace=False)
        others = np.setdiff1d(np.arange(num_accounts), np.concatenate([[source, collector], known]))
        others = rng.choice(others, size=num_mules - len(known), replace=False)
        mules = np.concatenate([known, others])

        duration = int(rng.integers(60, 901))
        send_times = start + rng.integers(0, duration // 2, size=num_mules)
        forward_times = rng.integers(send_times + 1, start + duration + 1)
        send_times[0], forward_times[-1] = start, start + duration
        for mule, sent, forwarded in zip(mules, send_times, forward_times):
            if start < shift_time:
                value = REPORT_LIMIT * rng.uniform(0.75, 0.99)
            else:
                value = rng.lognormal(6.0, 0.6)
            src += [source, mule]
            dst += [mule, collector]
            t += [sent, forwarded]
            amount += [value, value * rng.uniform(0.92, 0.99)]
            ring_ids += [ring, ring]
        ring += 1

    return (np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64),
            np.array(t, dtype=np.int64), np.array(amount), np.array(ring_ids, dtype=np.int64))


def _make_features(amount, channel, is_fraud, edge_dim, rng):
    count = len(amount)
    msg = rng.standard_normal((count, edge_dim)).astype(np.float32)
    log_amount = np.log1p(amount)
    msg[:, 0] = log_amount
    # fixed prior mean and std, not computed from the stream, so nothing leaks from the future
    msg[:, 1] = (log_amount - 4.5) / 1.5
    msg[:, 2:6] = np.eye(4)[channel]
    msg[:, 6] = rng.random(count) < np.where(is_fraud, 0.15, 0.05)  # new device
    msg[:, 7] = rng.random(count) < np.where(is_fraud, 0.12, 0.06)  # foreign location
    return msg


def generate_synthetic_fraud_ctdg(
    num_accounts: int = 5_000,
    num_edges: int = 150_000,
    fraud_rate: float = 0.01,
    horizon_seconds: int = 30 * DAY,
    edge_dim: int = 16,
    seed: int = 42,
) -> tuple[TemporalStream, dict[str, Any]]:
    """Benign payments plus source -> mules -> collector rings that change style halfway."""
    if edge_dim < NUM_SIGNAL_COLUMNS:
        raise ValueError(f"edge_dim must be at least {NUM_SIGNAL_COLUMNS}")
    if num_accounts < 20:
        raise ValueError("num_accounts must be at least 20")
    rng = np.random.default_rng(seed)
    shift_time = horizon_seconds // 2

    fraud_src, fraud_dst, fraud_t, fraud_amount, fraud_rings = _make_ring_edges(
        round(fraud_rate * num_edges), num_accounts, horizon_seconds, shift_time, rng)
    num_fraud = len(fraud_src)
    num_benign = num_edges - num_fraud
    src, dst, t = _make_benign_edges(num_benign, num_accounts, horizon_seconds, rng)
    amount = rng.lognormal(4.5, 1.5, num_benign)

    channel = np.empty(num_edges, dtype=np.int64)
    channel[:num_benign] = rng.choice(4, size=num_benign, p=BENIGN_CHANNELS)
    before = rng.choice(4, size=num_fraud, p=FRAUD_CHANNELS_BEFORE)
    after = rng.choice(4, size=num_fraud, p=FRAUD_CHANNELS_AFTER)
    channel[num_benign:] = np.where(fraud_t < shift_time, before, after)

    y = np.concatenate([np.zeros(num_benign, dtype=np.int64), np.ones(num_fraud, dtype=np.int64)])
    ring_ids = np.concatenate([np.full(num_benign, -1, dtype=np.int64), fraud_rings])
    stream = TemporalStream(
        src=np.concatenate([src, fraud_src]).astype(np.int64),
        dst=np.concatenate([dst, fraud_dst]).astype(np.int64),
        t=np.concatenate([t, fraud_t]).astype(np.int64),
        msg=_make_features(np.concatenate([amount, fraud_amount]), channel, y == 1, edge_dim, rng),
        y=y,
    )
    order = np.argsort(stream.t, kind="stable")
    metadata = {
        "ring_ids": ring_ids[order],
        "shift_timestamp": shift_time,
        "num_rings": int(fraud_rings.max() + 1) if num_fraud else 0,
    }
    return stream.select(order), metadata
