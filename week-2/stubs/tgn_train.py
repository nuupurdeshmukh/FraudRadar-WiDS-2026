"""Week 2 Stub 2: Golden TGN Execution Order & state hygiene contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


GOLDEN_STEP_ORDER: tuple[str, ...] = (
    "guard_check",
    "forward",
    "backward_and_step",
    "update_state",
    "insert_neighbors",
    "detach_memory",
)


@dataclass(frozen=True)
class EpochResult:
    """Metrics produced by one train + validation epoch."""

    epoch: int
    train_loss: float
    val_pr_auc: float
    val_recall_at_1pct: float
    val_seen_pr_auc: float
    val_unseen_pr_auc: float
    elapsed_sec: float
    peak_vram_mb: float = 0.0


def validate_step_order(events: Sequence[str], is_train: bool = True) -> None:
    """Raise ValueError if a batch violates the Golden TGN Execution Order.

    Rules:
    - ``guard_check`` must happen before ``forward``.
    - During training, ``backward_and_step`` must happen after ``forward`` and
      strictly before ``update_state``, ``insert_neighbors``, and ``detach_memory``.
    - ``detach_memory`` must run after ``update_state``.
    """
    positions = {name: i for i, name in enumerate(events)}
    required = GOLDEN_STEP_ORDER if is_train else (
        "guard_check",
        "forward",
        "update_state",
        "insert_neighbors",
        "detach_memory",
    )
    missing = [step for step in required if step not in positions]
    if missing:
        raise ValueError(f"Missing required TGN steps: {missing}")

    if positions["guard_check"] >= positions["forward"]:
        raise ValueError("LeakageGuard check must run strictly before forward.")

    if positions["forward"] >= positions["update_state"]:
        raise ValueError("memory.update_state() must run strictly after forward.")
    if positions["forward"] >= positions["insert_neighbors"]:
        raise ValueError("neighbor_loader.insert() must run strictly after forward.")

    if is_train:
        if positions["forward"] >= positions["backward_and_step"]:
            raise ValueError("backward_and_step must follow forward.")
        if positions["backward_and_step"] >= positions["update_state"]:
            raise ValueError(
                "memory.update_state() must run strictly after backward_and_step."
            )
        if positions["backward_and_step"] >= positions["insert_neighbors"]:
            raise ValueError(
                "neighbor_loader.insert() must run strictly after backward_and_step."
            )

    if positions["update_state"] >= positions["detach_memory"]:
        raise ValueError("memory.detach() must run after memory.update_state().")


def snapshot_tgn_state(memory: Any, neighbor_loader: Any) -> dict[str, Any]:
    """Deep-clone (memory, last_update, msg stores, neighbor_loader) before validation."""
    raise NotImplementedError(
        "Clone TGNMemory tensors/message stores and LastNeighborLoader state so "
        "validation updates never contaminate the next training epoch."
    )


def restore_tgn_state(memory: Any, neighbor_loader: Any, snapshot: Mapping[str, Any]) -> None:
    """Restore a state snapshot created by ``snapshot_tgn_state``."""
    raise NotImplementedError("Restore cloned TGNMemory and LastNeighborLoader state.")


def run_tgn_epoch(
    components: Mapping[str, Any],
    train_data: Any,
    val_data: Any,
    optimizer: Any,
    epoch: int,
    batch_size: int = 200,
    guard: Any | None = None,
) -> EpochResult:
    """Execute one causal epoch (train -> snapshot -> val) obeying GOLDEN_STEP_ORDER.

    Must:
    1. Call ``memory.reset_state()`` and ``neighbor_loader.reset_state()`` at epoch start.
    2. Stream ``train_data`` unshuffled (`shuffle=False`) in batches of ``batch_size``.
    3. Follow ``GOLDEN_STEP_ORDER`` on every batch (including ``memory.detach()``).
    4. Snapshot state at ``t_train_max`` before scoring ``val_data`` causally.
    5. Return an ``EpochResult`` with PR-AUC, Recall@Top-1%, and Seen/Unseen PR-AUC.
    """
    raise NotImplementedError(
        "Implement run_tgn_epoch following week-2/NOTES_TGN_MECHANICS.md."
    )
