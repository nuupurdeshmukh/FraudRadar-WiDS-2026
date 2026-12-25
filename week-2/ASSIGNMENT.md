# Week 2 Assignment: Continuous-Time TGN Pipeline & Config D

> **Rule for Week 2:** **Supervised BCE only (`Config D — Vanilla TGN`).** Do not add link-prediction pretraining, hard negatives, or Focal Loss yet—those arrive in Week 3. Your goal this week is a rock-solid, leakage-free, disconnect-safe TGN baseline.

---

## What You Need to Do

1. **Reading:**
   * Read [`NOTES_TGN_MECHANICS.md`](./NOTES_TGN_MECHANICS.md) and the curated Week 2 readings in [`README.md`](./README.md).
   * Trace every line of PyG's `examples/tgn.py` and verify how `msg_s_store` / `msg_d_store` lazily update `TGNMemory`.

2. **Complete the 4 Week 2 Stubs (`week-2/stubs/`):**
   * **`tgn_model.py`:** Wire `GraphAttentionEmbedding` (`1–2` layer `TransformerConv` with `TimeEncoder`) + `AnomalyHead` MLP + `TGNAnomalyDetector` wrapper (including safe base-rate bias init option for extreme imbalance).
   * **`tgn_train.py`:** Implement the **Golden TGN Execution Order** batch loop (`batch_size=200`, `shuffle=False`), strict post-step `update_state` $\rightarrow$ `insert` $\rightarrow$ `detach`, and clean train $\rightarrow$ val state cloning / `reset_state()` hygiene.
   * **`checkpointing.py`:** Implement atomic Drive checkpoint saving/resuming (`checkpoint_latest.pt`, `checkpoint_best.pt`) and the SQLite per-epoch metrics logger.
   * **`run_config_d.py`:** Run **Config D (`Vanilla TGN`)** across **D1–D4** for `seeds = 42, 123` (max `25 epochs`, early stopping patience `5`; cap **D2** `reddit` at `15 epochs` if needed to stay $\le 10$ min/run on T4).

3. **Verify Causality & Contracts:**
   * Run `pytest week-1/tests/ week-2/tests/ -v` and verify zero errors.
   * On Colab T4, enable `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=":4096:8"` and verify your `LeakageGuard` passes **4/4 invariants** (bit-for-bit Future-Perturbation Invariance) and catches **3/3 planted traps**.

---

## End-of-Week Deliverables (Push to Your Repo & Share Link)

- [ ] **Completed Code:** All 4 stubs implemented with `pytest week-2/tests/ -v` passing.
- [ ] **LeakageGuard Certificate:** Proof that your TGN pipeline passes 4/4 invariants (including GPU Future-Perturbation Invariance) and vetoes all 3 planted traps.
- [ ] **Config D Validation Leaderboard:** Table across **D1–D4** (`seeds = 42, 123`) comparing **Config D (`Vanilla TGN`)** against Week 1 **`Configs A, B, C`** on `PR-AUC`, `Recall@Top-1% Alerts`, `Seen (Transductive) PR-AUC`, `Unseen (Inductive) PR-AUC`, runtime, and peak VRAM. *(Never touch the locked 15% test split.)*
- [ ] **Checkpointing Proof:** SQLite metrics log showing at least one clean resume from a saved epoch checkpoint.
- [ ] **3 Forensic Error Analyses (`week-2/REPORT.md` or `.pdf`):** Pick 3 concrete validation failures/disagreements between `Config D` and `Config B` and explain the mechanism (e.g., lazy GRU gradient starvation under sparse `y=1`, cold-start unseen nodes, or stale neighborhood attention).
