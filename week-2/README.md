# Week 2: Continuous-Time TGN Pipeline, Colab Resilience & Vanilla TGN (`Config D`)

> **Week 2 Rule:** **No link-prediction pretraining or Focal Loss yet.** Wire `TGNMemory` + `LastNeighborLoader` + `TransformerConv` cleanly on a 15 GB Colab T4 without OOMs, disconnects, or time-travel bugs—and establish the honest supervised **Config D (`Vanilla TGN`)** benchmark against your Week 1 `Causal Rolling LightGBM` (`Config B`).

---

## 1. Learning Objectives

By the end of Week 2, you will be able to:
1. Build a strictly causal PyTorch Geometric **Temporal Graph Network (TGN)** pipeline combining `TGNMemory` (GRU updater + last-message aggregator + `TimeEncoder`), `LastNeighborLoader(num_nodes, size=10)`, `TransformerConv` attention embedding, and an `AnomalyHead` MLP.
2. Enforce the **Golden TGN Execution Order** inside every unshuffled batch (`batch_size=200`), ensuring `memory.update_state()` and `neighbor_loader.insert()` execute strictly **after** `loss.backward()` and `optimizer.step()`, followed immediately by `memory.detach()`.
3. Implement **Train $\rightarrow$ Val state snapshotting & `reset_state()` hygiene** so validation updates never bleed into Epoch $e+1$.
4. Add **Google Drive + SQLite atomic epoch checkpointing** so Colab T4 disconnects never lose completed epochs and VRAM stays flat (`~2.5–4.0 GB`).
5. Train and audit **Config D (`Vanilla TGN` — supervised BCE only)** across `D1–D4` (`seeds = 42, 123`), pass all **4/4 `LeakageGuard` invariants** (including bit-for-bit Future-Perturbation Invariance on GPU), and write **3 forensic error analyses**.

---

## 2. Day-by-Day Execution Plan

| Days | Milestone | Key Files to Implement |
| :--- | :--- | :--- |
| **Days 1–2** | Read [`NOTES_TGN_MECHANICS.md`](./NOTES_TGN_MECHANICS.md) + core Week 2 readings. Wire `TGNMemory`, `LastNeighborLoader`, `GraphAttentionEmbedding` (`TransformerConv`), and `AnomalyHead` with the **Golden TGN Execution Order**. | [`stubs/tgn_model.py`](./stubs/tgn_model.py)<br>[`stubs/tgn_train.py`](./stubs/tgn_train.py) |
| **Days 3–4** | Implement Drive checkpoint save/resume (`checkpoint_latest.pt`, `checkpoint_best.pt`) + SQLite epoch logger. Enforce train $\rightarrow$ val state cloning/reset hygiene and make all Week 2 contract tests pass. | [`stubs/checkpointing.py`](./stubs/checkpointing.py)<br>[`tests/test_week2_contracts.py`](./tests/test_week2_contracts.py) |
| **Days 5–6** | Train **Config D (`Vanilla TGN`)** across `D1–D4` (`seeds = 42, 123`; cap `D2` `reddit` at 15 epochs if needed to stay $\le 10$ min/run). Verify `LeakageGuard` passes 4/4 invariants & vetoes 3/3 traps on GPU (`torch.use_deterministic_algorithms(True)`). | [`stubs/run_config_d.py`](./stubs/run_config_d.py) |
| **Day 7** | Compile the **`Config D` validation table** alongside Week 1 `Configs A–C`, verify your **`LeakageGuard` certificate**, and write **3 hand-analyzed forensic error cases**. | Checkpoint 2 PR / Submission |

---

## 3. The Golden TGN Execution Order (Non-Negotiable)

Inside every unshuffled batch (`batch_size=200`, `TemporalDataLoader(shuffle=False)`):

1. **Pre-forward `LeakageGuard` check** on `memory.last_update` and `LastNeighborLoader` edge timestamps (all strictly `< batch.t.min()` or within causal batch ordering).
2. **Fetch past neighbors & node memories** $\rightarrow$ run `TransformerConv` with `TimeEncoder(Δt)` $\rightarrow$ compute `AnomalyHead` logits.
3. *(Train only)* Compute supervised **BCE loss**, call `loss.backward()`, and call `optimizer.step()`.
4. **ONLY NOW** call:
   - `memory.update_state(src, dst, t, msg)`
   - `neighbor_loader.insert(src, dst)`
   - `memory.detach()` *(mandatory every batch — truncates BPTT & keeps T4 VRAM under ~3.5 GB)*

### Train $\rightarrow$ Val State Hygiene
- Start every training epoch with `memory.reset_state()` and `neighbor_loader.reset_state()`.
- After finishing `train_loader` (state is causally at $t_{\text{train\_max}}$), **clone/snapshot** `(memory.memory, memory.last_update, neighbor_loader)` before scoring `val_loader`—or reset cleanly at the start of the next epoch—so validation interactions **never** leak into Epoch $e+1$.

---

## 4. Curated Week 2 Reading List

Read these in order (~95 minutes total):

1. **[TGN Mechanics & Colab Survival Notes (`NOTES_TGN_MECHANICS.md`)](./NOTES_TGN_MECHANICS.md)** *(20 mins — Start Here!)*
   - Lazy message evaluation in PyG `TGNMemory`, why `memory.detach()` does *not* zero GRU gradients, train $\rightarrow$ val state hygiene, and extreme-imbalance gradient starvation.
2. **[Temporal Graph Networks for Deep Learning on Dynamic Graphs (TGN)](https://arxiv.org/abs/2006.10637)** — *Rossi et al. (2020)* *(45 mins — Core Paper)*
   - **Focus:** Section 3 (5 modules: Memory, Message Function, Message Aggregator, Memory Updater, Embedding Module) and **Section 3.1** (1-step lagged message updates + graph attention to cure memory staleness).
3. **[Official PyTorch Geometric `examples/tgn.py`](https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py)** + **[`TGNMemory` Docs](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.models.TGNMemory.html)** *(20 mins — Read Every Line)*
   - Note that `examples/tgn.py` solves **link prediction**, whereas FraudRadar solves **dynamic anomaly classification (`batch.y`)**.
4. **[PyTorch Reproducibility & Determinism Guide](https://pytorch.org/docs/stable/notes/randomness.html)** *(10 mins)*
   - `torch.use_deterministic_algorithms(True)` and `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"` so Future-Perturbation Invariance passes bit-for-bit (`0.0` diff) on a T4 GPU.

---

## 5. Quickstart (CPU Contract Tests)

```bash
pytest week-1/tests/ week-2/tests/ -v
```

---

## 6. Week 2 Deliverable Checklist (Checkpoint 2 Gate)

Before unlocking Week 3 (`Two-Stage Pretraining & Defenses`), verify every box below:

- [ ] **All Contract Tests Green:** `pytest week-2/tests/ -v` passes with zero errors.
- [ ] **Golden Execution Order Verified:** Pre-forward causality check runs on every batch; `memory.update_state()`, `neighbor_loader.insert()`, and `memory.detach()` run strictly *after* `optimizer.step()`.
- [ ] **Colab Resilience Active:** Drive checkpoints (`checkpoint_latest.pt`, `checkpoint_best.pt`) + SQLite per-epoch logging (`train_loss`, `val_pr_auc`, `val_recall_at_1pct`, `epoch_sec`) verified across a simulated disconnect/resume.
- [ ] **`LeakageGuard` Certificate (GPU):** 4/4 invariants passed (including bit-for-bit Future-Perturbation Invariance with deterministic algorithms enabled) and 3/3 planted traps vetoed.
- [ ] **`Config D` Validation Table (`D1–D4`, Seeds `42` & `123`):** Reports Validation `PR-AUC`, `Recall@Top-1% Alerts`, `Seen (Transductive) PR-AUC`, `Unseen (Inductive) PR-AUC`, wall-clock runtime, and peak VRAM alongside Week 1 `Configs A–C`.
- [ ] **3 Forensic Error Analyses:** Concrete event-level diagnoses explaining *why* Vanilla TGN wins or loses against `Config B (Causal Rolling LightGBM)` (e.g., GRU gradient starvation under 99.9% negatives, cold-start inductive nodes, or burst cadence).
