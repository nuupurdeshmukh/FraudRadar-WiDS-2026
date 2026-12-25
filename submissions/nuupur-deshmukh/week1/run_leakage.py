"""D1 leakage experiment: how much does each planted trap inflate validation PR-AUC?

Every row uses the same LightGBM settings, so only the features or the split change.
The locked last 15% is not used here, so "full timeline" means train + val.
"""

import json
import time

from load_data import HERE, load_train_val

import numpy as np
from stubs.baselines import (
    DEFAULT_PARAMS,
    fit_lgbm,
    make_datasets,
    rolling_feature_matrices,
    val_metrics,
)
from stubs.leakage_guard import (
    LeakageGuard,
    LeakageGuardError,
    inject_trap_full_timeline_stats,
    inject_trap_pre_update_features,
    inject_trap_random_split,
    node_history_counters,
)
from stubs.splits_and_metrics import concat_streams
from stubs.causal_features import extract_causal_rolling_features

SEEDS = [42, 123]
OUT_FILE = HERE / "results" / "leakage_D1.json"


def with_msg(stream, msg):
    copy = stream.select(slice(None))
    copy.msg = msg
    return copy


def score(train, val, seed):
    names = [f"f{i}" for i in range(train.msg.shape[1])]
    model = fit_lgbm(*make_datasets(train.msg, train.y, val.msg, val.y, names), DEFAULT_PARAMS, seed)
    return val_metrics(train, val, model.predict(val.msg))


def add_columns(stream, columns):
    return with_msg(stream, np.hstack([stream.msg, columns]))


def is_vetoed(check, *args):
    try:
        check(*args)
        return False
    except LeakageGuardError as error:
        print("  guard:", error, flush=True)
        return True


def memory_state_for_batch(stream, batch_start, batch_size, update_first):
    """Last update time per node when a batch is scored, and the newest edge in memory."""
    seen_until = batch_start + batch_size if update_first else batch_start
    last_update = np.full(stream.num_nodes, -1, dtype=np.int64)
    np.maximum.at(last_update, stream.src[:seen_until], stream.t[:seen_until])
    np.maximum.at(last_update, stream.dst[:seen_until], stream.t[:seen_until])
    newest = np.arange(seen_until - 10, seen_until)
    batch = slice(batch_start, batch_start + batch_size)
    return (stream.src[batch], stream.dst[batch], stream.t[batch],
            last_update, newest, stream.t[newest], batch_start)


def main():
    train, val = load_train_val("D1")
    pool = concat_streams(train, val)
    cut = train.num_events
    x_train, x_val, _ = rolling_feature_matrices(train, val)
    clean = with_msg(pool, np.vstack([x_train, x_val]))

    history = (pool.src, pool.dst, pool.t, pool.y)
    pre_update = inject_trap_pre_update_features(*history)
    timeline = inject_trap_full_timeline_stats(pool)
    variants = {
        "clean": clean,
        "trap2_pre_update": add_columns(clean, pre_update),
        "trap3_full_timeline": add_columns(clean, timeline),
        # extra rows that show where the inflation comes from
        "control_correct_counters": add_columns(clean, node_history_counters(*history, update_first=False)),
        "trap3_degree_and_pagerank_only": add_columns(clean, timeline[:, :4]),
        "trap3_fraud_rates_only": add_columns(clean, timeline[:, 4:]),
    }

    results = {name: {} for name in [*variants, "trap1_random_split"]}
    for seed in SEEDS:
        for name, stream in variants.items():
            results[name][seed] = score(stream.slice_events(0, cut),
                                        stream.slice_events(cut, stream.num_events), seed)
            print(time.strftime("%H:%M:%S"), name, seed, results[name][seed], flush=True)
        # same val size as the clean split, but drawn at random
        random_train, random_val, _ = inject_trap_random_split(
            clean, val_ratio=val.num_events / clean.num_events, test_ratio=0.0, seed=seed)
        results["trap1_random_split"][seed] = {
            **score(random_train, random_val, seed),
            "val_base_rate": float(random_val.y.mean()), "val_frauds": int(random_val.y.sum())}
        print("trap1_random_split", seed, results["trap1_random_split"][seed], flush=True)

    # now check that the guard catches the traps and passes the clean pipeline
    names = [f"f{i}" for i in range(clean.msg.shape[1])]
    clean_model = fit_lgbm(*make_datasets(x_train, train.y, x_val, val.y, names), DEFAULT_PARAMS, 42)

    def clean_predict(stream):
        rolling, _ = extract_causal_rolling_features(stream.src, stream.dst, stream.t)
        return clean_model.predict(np.hstack([stream.msg, rolling]))

    leaky = add_columns(pool, timeline)
    leaky_names = [f"f{i}" for i in range(leaky.msg.shape[1])]
    leaky_model = fit_lgbm(*make_datasets(leaky.msg[:cut], train.y, leaky.msg[cut:], val.y, leaky_names),
                           DEFAULT_PARAMS, 42)

    def leaky_predict(stream):
        return leaky_model.predict(add_columns(stream, inject_trap_full_timeline_stats(stream)).msg)

    t_star = int(np.median(val.t))
    # cut train in two so there are three parts to check without the locked test
    middle_start = int(np.searchsorted(train.t, train.t[cut // 2], side="right"))
    head = train.slice_events(0, middle_start)
    middle = train.slice_events(middle_start, cut)
    LeakageGuard.check_split_monotonicity(head, middle, val)
    LeakageGuard.check_pre_forward_timestamps(*memory_state_for_batch(pool, cut, 200, False))
    LeakageGuard.check_future_perturbation_invariance(clean_predict, pool, t_star)
    shuffled = LeakageGuard.check_shuffled_label_collapse(
        lambda a, b, seed: score(a, b, seed)["pr_auc"],
        with_msg(train, x_train), with_msg(val, x_val))

    guard = {
        "clean_passes_all_4": True,
        "shuffled_label_pr_auc": shuffled,
        "trap1_caught": is_vetoed(LeakageGuard.check_split_monotonicity,
                                  *inject_trap_random_split(pool)),
        "trap2_caught": is_vetoed(LeakageGuard.check_pre_forward_timestamps,
                                  *memory_state_for_batch(pool, cut, 200, True)),
        "trap3_caught": is_vetoed(LeakageGuard.check_future_perturbation_invariance,
                                  leaky_predict, pool, t_star),
    }
    print(guard, flush=True)
    OUT_FILE.parent.mkdir(exist_ok=True)
    OUT_FILE.write_text(json.dumps({
        "val_base_rate": float(val.y.mean()), "val_frauds": int(val.y.sum()),
        "runs": results, "guard": guard}, indent=1) + "\n")


if __name__ == "__main__":
    main()
