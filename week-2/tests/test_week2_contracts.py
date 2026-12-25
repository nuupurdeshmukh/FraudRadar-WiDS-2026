"""CPU-runnable Week 2 contract tests for FraudRadar.

Run from repository root:
    pytest week-2/tests/ -v
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

WEEK2_DIR = Path(__file__).resolve().parents[1]


def _load_week2_stub(name: str) -> ModuleType:
    module_name = f"_week2_stubs_{name}"
    spec = importlib.util.spec_from_file_location(
        module_name, WEEK2_DIR / "stubs" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_checkpointing = _load_week2_stub("checkpointing")
_run_config_d = _load_week2_stub("run_config_d")
_tgn_model = _load_week2_stub("tgn_model")
_tgn_train = _load_week2_stub("tgn_train")

fetch_run_epochs = _checkpointing.fetch_run_epochs
init_metrics_db = _checkpointing.init_metrics_db
log_epoch_metric = _checkpointing.log_epoch_metric
DEFAULT_SEEDS = _run_config_d.DEFAULT_SEEDS
SUPPORTED_DATASETS = _run_config_d.SUPPORTED_DATASETS
build_parser = _run_config_d.build_parser
TGNConfig = _tgn_model.TGNConfig
compute_base_rate_bias = _tgn_model.compute_base_rate_bias
GOLDEN_STEP_ORDER = _tgn_train.GOLDEN_STEP_ORDER
validate_step_order = _tgn_train.validate_step_order


class TestTGNModelContracts:
    def test_default_config_matches_colab_budget(self) -> None:
        cfg = TGNConfig()
        assert cfg.batch_size == 200
        assert cfg.num_neighbors == 10
        assert cfg.max_epochs <= 25
        assert cfg.patience == 5

    def test_base_rate_bias_calibration(self) -> None:
        bias_reddit = compute_base_rate_bias(0.0005)
        assert math.isclose(bias_reddit, math.log(0.0005 / 0.9995), rel_tol=1e-6)
        assert bias_reddit < -7.5
        assert math.isclose(compute_base_rate_bias(0.5), 0.0, abs_tol=1e-7)


class TestGoldenExecutionOrder:
    def test_valid_train_order_passes(self) -> None:
        validate_step_order(GOLDEN_STEP_ORDER, is_train=True)

    def test_valid_eval_order_passes(self) -> None:
        eval_order = (
            "guard_check",
            "forward",
            "update_state",
            "insert_neighbors",
            "detach_memory",
        )
        validate_step_order(eval_order, is_train=False)

    def test_pre_backward_memory_update_is_rejected(self) -> None:
        leaky_order = (
            "guard_check",
            "forward",
            "update_state",
            "backward_and_step",
            "insert_neighbors",
            "detach_memory",
        )
        with pytest.raises(ValueError, match="update_state"):
            validate_step_order(leaky_order, is_train=True)

    def test_missing_detach_is_rejected(self) -> None:
        oom_order = (
            "guard_check",
            "forward",
            "backward_and_step",
            "update_state",
            "insert_neighbors",
        )
        with pytest.raises(ValueError, match="detach_memory"):
            validate_step_order(oom_order, is_train=True)

    def test_late_guard_check_is_rejected(self) -> None:
        bad_order = (
            "forward",
            "guard_check",
            "backward_and_step",
            "update_state",
            "insert_neighbors",
            "detach_memory",
        )
        with pytest.raises(ValueError, match="LeakageGuard"):
            validate_step_order(bad_order, is_train=True)

    def test_eval_pre_forward_update_is_rejected(self) -> None:
        leaky_eval_order = (
            "guard_check",
            "update_state",
            "forward",
            "insert_neighbors",
            "detach_memory",
        )
        with pytest.raises(ValueError, match="update_state"):
            validate_step_order(leaky_eval_order, is_train=False)

    def test_eval_pre_forward_insert_is_rejected(self) -> None:
        leaky_eval_order = (
            "guard_check",
            "insert_neighbors",
            "forward",
            "update_state",
            "detach_memory",
        )
        with pytest.raises(ValueError, match="insert"):
            validate_step_order(leaky_eval_order, is_train=False)


class TestSQLiteCheckpointing:
    def test_epoch_log_roundtrip_and_upsert(self, tmp_path: Path) -> None:
        db = init_metrics_db(tmp_path / "metrics.sqlite")
        log_epoch_metric(
            db,
            run_id="D_D1_42",
            config="D",
            dataset="D1",
            seed=42,
            epoch=1,
            train_loss=0.12,
            val_pr_auc=0.18,
            val_recall_at_1pct=0.45,
            elapsed_sec=14.2,
            peak_vram_mb=2450.0,
        )
        # Resume/overwrite same epoch atomically
        log_epoch_metric(
            db,
            run_id="D_D1_42",
            config="D",
            dataset="D1",
            seed=42,
            epoch=1,
            train_loss=0.11,
            val_pr_auc=0.20,
            val_recall_at_1pct=0.50,
            elapsed_sec=13.9,
            peak_vram_mb=2460.0,
        )
        rows = fetch_run_epochs(db, "D_D1_42")
        assert len(rows) == 1
        assert math.isclose(rows[0]["val_pr_auc"], 0.20, rel_tol=1e-6)
        assert rows[0]["dataset"] == "D1"


class TestConfigDRunnerCLI:
    def test_parser_defaults(self) -> None:
        assert SUPPORTED_DATASETS == ("D1", "D2", "D3", "D4")
        assert DEFAULT_SEEDS == (42, 123)
        args = build_parser().parse_args([])
        assert args.dataset == "D1"
        assert args.seed == 42
        assert args.batch_size == 200
        assert args.epochs == 25
