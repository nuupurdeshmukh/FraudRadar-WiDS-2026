"""Config A (raw features), Config B (rolling features + Optuna) and Config C (GraphSAGE)."""

from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna

from stubs.causal_features import extract_causal_rolling_features
from stubs.splits_and_metrics import TemporalStream, compute_fraud_metrics, concat_streams

MAX_ROUNDS = 500
EARLY_STOPPING_ROUNDS = 50
NUM_THREADS = 8

DEFAULT_PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 1.0,
}


def val_metrics(train: TemporalStream, val: TemporalStream, scores: np.ndarray) -> dict[str, float]:
    seen_nodes = set(np.union1d(train.src, train.dst).tolist())
    return compute_fraud_metrics(val.y, scores, val.src, val.dst, seen_nodes)


def make_datasets(x_train, y_train, x_val, y_val, names):
    # pre-filter off, otherwise min_child_samples can't change between Optuna trials
    options = {"feature_pre_filter": False, "verbose": -1, "num_threads": NUM_THREADS}
    train_set = lgb.Dataset(x_train, y_train, feature_name=names, params=options, free_raw_data=False)
    val_set = lgb.Dataset(x_val, y_val, reference=train_set, params=options, free_raw_data=False)
    return train_set, val_set


def fit_lgbm(train_set, val_set, params: dict[str, Any], seed: int) -> lgb.Booster:
    fixed = {
        "objective": "binary",
        "metric": "average_precision",
        "subsample_freq": 1,
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "feature_pre_filter": False,
        "num_threads": NUM_THREADS,
        "verbose": -1,
    }
    return lgb.train({**fixed, **params}, train_set, num_boost_round=MAX_ROUNDS,
                     valid_sets=[val_set],
                     callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])


def rolling_feature_matrices(train: TemporalStream, val: TemporalStream):
    """Raw msg plus rolling features. Val rows keep their history from train."""
    both = concat_streams(train, val)
    rolling, rolling_names = extract_causal_rolling_features(both.src, both.dst, both.t)
    x = np.hstack([both.msg, rolling])
    names = [f"msg_{i}" for i in range(both.msg.shape[1])] + rolling_names
    cut = train.num_events
    return x[:cut], x[cut:], names


def run_config_a_feature_only_lgbm(
    train: TemporalStream,
    val: TemporalStream,
    seed: int = 42,
) -> dict[str, Any]:
    started = time.perf_counter()
    names = [f"msg_{i}" for i in range(train.msg.shape[1])]
    model = fit_lgbm(*make_datasets(train.msg, train.y, val.msg, val.y, names), DEFAULT_PARAMS, seed)
    seconds = time.perf_counter() - started
    scores = model.predict(val.msg)
    return {
        "val_probs": scores,
        "val_metrics": val_metrics(train, val, scores),
        "model": model,
        "train_seconds": seconds,
    }


def run_config_b_causal_rolling_lgbm_optuna(
    train: TemporalStream,
    val: TemporalStream,
    n_trials: int = 50,
    seed: int = 42,
    storage: str | None = None,
    study_name: str | None = None,
) -> dict[str, Any]:
    """Pass storage and study_name to be able to resume after an interruption."""
    started = time.perf_counter()
    x_train, x_val, names = rolling_feature_matrices(train, val)
    train_set, val_set = make_datasets(x_train, train.y, x_val, val.y, names)

    # same features with Config A's settings, to separate the feature gain from the tuning gain
    untuned = fit_lgbm(train_set, val_set, DEFAULT_PARAMS, seed)
    untuned_metrics = val_metrics(train, val, untuned.predict(x_val))

    def objective(trial):
        trial_started = time.perf_counter()
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 25.0, log=True),
        }
        scores = fit_lgbm(train_set, val_set, params, seed).predict(x_val)
        trial.set_user_attr("seconds", time.perf_counter() - trial_started)
        return val_metrics(train, val, scores)["pr_auc"]

    study = optuna.create_study(direction="maximize", storage=storage, study_name=study_name,
                                load_if_exists=storage is not None)
    done = len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE]))
    # after a restart, reusing the same sampler seed would repeat the first random trials
    study.sampler = optuna.samplers.TPESampler(seed=seed + 1000 * len(study.trials))
    if done < n_trials:
        study.optimize(objective, n_trials=n_trials - done)

    model = fit_lgbm(train_set, val_set, study.best_params, seed)
    seconds = time.perf_counter() - started
    scores = model.predict(x_val)
    return {
        "val_probs": scores,
        "val_metrics": val_metrics(train, val, scores),
        "best_params": study.best_params,
        "feature_importances": dict(zip(names, model.feature_importance("gain").tolist())),
        "model": model,
        "train_seconds": seconds,
        "untuned_metrics": untuned_metrics,
        "num_trials": len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE])),
        "resumed_from_trial": done,
    }


def _static_node_features(train: TemporalStream, msg: np.ndarray, num_nodes: int) -> np.ndarray:
    # mean edge features and degree, from train edges only. Unseen nodes stay at zero.
    out = np.zeros((num_nodes, msg.shape[1] + 2), dtype=np.float32)
    out_degree = np.bincount(train.src, minlength=num_nodes)
    in_degree = np.bincount(train.dst, minlength=num_nodes)
    np.add.at(out, (train.src, slice(0, msg.shape[1])), msg)
    np.add.at(out, (train.dst, slice(0, msg.shape[1])), msg)
    out[:, :-2] /= np.maximum(1, out_degree + in_degree)[:, None]
    out[:, -2] = np.log1p(out_degree)
    out[:, -1] = np.log1p(in_degree)
    return out


def run_config_c_static_graphsage(
    train: TemporalStream,
    val: TemporalStream,
    hidden_dim: int = 64,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    import torch
    from torch import nn
    from torch_geometric.nn import SAGEConv

    class EdgeClassifier(nn.Module):
        def __init__(self, node_dim, edge_dim):
            super().__init__()
            self.conv1 = SAGEConv(node_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim)
            self.head = nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(hidden_dim, 1))

        def forward(self, x, edge_index, src, dst, msg):
            h = self.conv1(x, edge_index).relu()
            h = self.conv2(h, edge_index)
            return self.head(torch.cat([h[src], h[dst], msg], dim=1)).squeeze(1)

    started = time.perf_counter()
    torch.manual_seed(seed)
    torch.set_num_threads(NUM_THREADS)
    num_nodes = max(train.num_nodes, val.num_nodes)

    mean, std = train.msg.mean(axis=0), train.msg.std(axis=0) + 1e-6
    train_msg, val_msg = (train.msg - mean) / std, (val.msg - mean) / std
    x = torch.from_numpy(_static_node_features(train, train_msg, num_nodes)).to(device)

    # the graph is built from train edges only, both directions, repeated pairs merged
    pairs = np.unique(np.stack([train.src, train.dst]), axis=1)
    edge_index = torch.from_numpy(np.hstack([pairs, pairs[::-1]])).to(device)

    def to_tensors(stream, msg):
        return [torch.from_numpy(a).to(device) for a in (stream.src, stream.dst, msg)]

    train_src, train_dst, train_edges = to_tensors(train, train_msg)
    val_inputs = to_tensors(val, val_msg)
    labels = torch.from_numpy(train.y).float().to(device)

    model = EdgeClassifier(x.shape[1], train.msg.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # full inverse-frequency weights would be about 2000 on D2, so cap at 25
    positives = max(1, int(train.y.sum()))
    pos_weight = torch.tensor(min(25.0, (train.num_events - positives) / positives), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_pr_auc, best_epoch, best_scores = -1.0, 0, None
    epoch_pr_auc = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in torch.randperm(train.num_events, device=device).split(1024):
            optimizer.zero_grad()
            logits = model(x, edge_index, train_src[batch], train_dst[batch], train_edges[batch])
            loss_fn(logits, labels[batch]).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            scores = torch.sigmoid(model(x, edge_index, *val_inputs)).cpu().numpy()
        pr_auc = val_metrics(train, val, scores)["pr_auc"]
        epoch_pr_auc.append(pr_auc)
        if pr_auc > best_pr_auc:
            best_pr_auc, best_epoch, best_scores = pr_auc, epoch, scores
        elif epoch - best_epoch >= patience:
            break

    return {
        "val_probs": best_scores,
        "val_metrics": val_metrics(train, val, best_scores),
        "best_epoch": best_epoch,
        "train_seconds": time.perf_counter() - started,
        "epoch_pr_auc": epoch_pr_auc,
    }
