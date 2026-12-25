"""Load D1 to D4, check them against the saved manifests and return only train and val."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[2] / "data"
MANIFEST_DIR = HERE / "manifests"
sys.path.insert(0, str(HERE))

from stubs.leakage_guard import LeakageGuard
from stubs.splits_and_metrics import (
    TemporalStream,
    strict_chronological_split,
    verify_test_manifest,
)
from stubs.synth_fraud_ring import generate_synthetic_fraud_ctdg

JODIE_NAMES = {"D1": "wikipedia", "D2": "reddit", "D3": "mooc"}
DATASETS = ["D1", "D2", "D3", "D4"]


def load_stream(name):
    if name == "D4":
        return generate_synthetic_fraud_ctdg()[0]
    from torch_geometric.datasets import JODIEDataset

    data = JODIEDataset(str(DATA_DIR), JODIE_NAMES[name])[0]
    return TemporalStream(
        src=data.src.numpy().astype("int64"),
        dst=data.dst.numpy().astype("int64"),
        t=data.t.numpy().astype("int64"),
        msg=data.msg.numpy().astype("float32"),
        y=data.y.numpy().astype("int64"),
    )


def load_train_val(name):
    train, val, test, manifest = strict_chronological_split(load_stream(name))
    LeakageGuard.check_split_monotonicity(train, val, test)
    path = MANIFEST_DIR / f"{name}.json"
    if not path.exists():
        MANIFEST_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(manifest) + "\n")
    verify_test_manifest(test, json.loads(path.read_text()))
    return train, val


if __name__ == "__main__":
    for name in DATASETS:
        train, val = load_train_val(name)
        print(name, "train", train.num_events, "val", val.num_events,
              "train frauds", train.y.sum(), "val frauds", val.y.sum(),
              "nodes", max(train.num_nodes, val.num_nodes), "msg dim", train.msg.shape[1], flush=True)
