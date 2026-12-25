# Week 2 Notes: TGN Mechanics, Causality & Colab T4 Survival

> *Read this before writing a single line of `TGNMemory` code. Most broken TGN repos fail silently in one of three places: message timing, BPTT memory leaks, or validation-to-epoch state bleed.*

---

## 1. The 5 Core Modules of a Continuous-Time TGN

Following Rossi et al. (2020), a **Temporal Graph Network (TGN)** processes a chronological stream of events $e_i = (u_i, v_i, t_i, \mathbf{m}_i)$:

1. **Memory ($\mathbf{s}_u(t)$):** A compressed per-node state vector summarizing node $u$'s interaction history strictly before time $t$. Updated lazily as events arrive.
2. **Message Function:** Converts an interaction into raw messages for source and destination:
   $$\mathbf{m}_{u \to v}(t) = \text{Msg}\big(\mathbf{s}_u(t^-),\; \mathbf{s}_v(t^-),\; t - t_u^-,\; \mathbf{e}_{uv}(t)\big)$$
3. **Message Aggregator:** When a node appears multiple times inside the same batch, merges its raw messages (PyG default: **last-message aggregator** keeping the most recent interaction).
4. **Memory Updater:** A recurrent cell (`GRUCell`) that folds the aggregated message into the previous memory:
   $$\mathbf{s}_u(t) = \text{GRU}\big(\bar{\mathbf{m}}_u(t),\; \mathbf{s}_u(t^-)\big)$$
5. **Embedding Module (`TransformerConv`):** Attends over node $u$'s $k$ most recent **past** neighbors (`LastNeighborLoader`) using relative time encodings $\Phi(t - t')$:
   $$\mathbf{z}_u(t) = \sum_{j \in \mathcal{N}_u^k(t^-)} \alpha_{uj}(t)\,\big(\mathbf{W}_V [\mathbf{s}_j(t^-) \,\|\, \Phi(t - t_j') \,\|\, \mathbf{e}_{uj}]\big)$$
   **Why this matters:** Memory alone goes **stale** for inactive nodes. Graph attention over recently active neighbors keeps embeddings fresh without waiting for the node itself to act again.

---

## 2. The Lazy-Update Puzzle: How `memory.detach()` Still Trains the GRU

A classic question in PyG's `TGNMemory`:
> *If we call `memory.update_state()` AFTER `loss.backward()`, and `memory.detach()` right after that, how does the GRU inside `TGNMemory` ever receive gradients?*

**Answer:** PyG evaluates messages **lazily**:
- During batch $b - 1$, `memory.update_state(src, dst, t, msg)` only **stores** raw event tuples into `msg_s_store` and `msg_d_store`.
- During batch $b$'s **forward pass**, calling `memory(n_id)` triggers the differentiable `msg_module` + `gru` over those stored messages from batch $b - 1$ to compute the current tensor $\mathbf{s}(t^-)$.
- `loss.backward()` backpropagates cleanly through **that 1-step GRU update** into the GRU and `TimeEncoder` weights.
- `memory.detach()` then cuts the graph **between** batch $b$ and batch $b + 1$, keeping truncated BPTT at depth 1 and VRAM flat.

**Consequence (and preview of Week 3):** On a `0.05%` anomaly stream, 99.9% of batches contain almost zero positive labels (`y = 1`). Under 1-step truncated BPTT with supervised BCE alone (**Config D**), the GRU receives weak, sparse gradient signal (**gradient starvation**)—which is why you will carefully observe and diagnose where `Vanilla TGN` trails your `Config B` LightGBM baseline!

---

## 3. Golden TGN Execution Order & State Hygiene

For every unshuffled batch $b = (u, v, t, \mathbf{m}, y)$ from `TemporalDataLoader(shuffle=False)`:

```text
1. LeakageGuard pre-forward check   (stored neighbor & memory timestamps < batch.t.min())
2. n_id, edge_index, e_id = neighbor_loader(n_id)
   z, last_update = memory(n_id)
   z = gnn(z, last_update, edge_index, t[e_id], msg[e_id])
   logits = anomaly_head(z[src_idx], z[dst_idx])
3. (train only) loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
4. memory.update_state(src, dst, t, msg)
   neighbor_loader.insert(src, dst)
   memory.detach()
```

### Never Leak Validation Back Into Training
- At the **start of every training epoch**, call:
  ```python
  memory.reset_state()
  neighbor_loader.reset_state()
  ```
- At the end of `train_loader`, the state sits causally at $t_{\text{train\_max}}$. Clone/snapshot `(memory.memory, memory.last_update, neighbor_loader)` before iterating through `val_loader` (or strictly reset before the next epoch) so validation events never contaminate Epoch $e + 1$.

---

## 4. Free Google Colab T4 Survival Guide

Peak VRAM stays **under 3.5 GB** on a 15 GB T4 (even on 672k-edge `reddit`) if you follow these rules:

1. **Fast PyG Install (No C++ Compilation):**
   ```bash
   pip install -q torch_geometric lightgbm optuna
   ```
2. **Always Call `memory.detach()` + `LastNeighborLoader(size=10)`:**
   Skipping `memory.detach()` builds a 157k-step autograd graph and OOMs by Batch ~25.
3. **Move `TemporalData` to GPU Once:**
   Even `672k × 172` float32 on `reddit` is only **~460 MB** of VRAM. Keeping `data` on `cuda` removes PCIe transfer overhead and speeds up epochs by **3×–4×**.
4. **Calibrated Final-Layer Bias Init (Optional Diagnostic Check):**
   At positive rate $\pi = 0.0005$, a zero-initialized output bias predicts $p = 0.50$ on every edge and triggers massive initial BCE gradient shock. Initializing the final logit bias to:
   $$b_0 = \log\left(\frac{\pi}{1 - \pi}\right) \approx -7.6$$
   starts Epoch 1 calibrated near the base rate.
5. **Drive + SQLite Atomic Epoch Checkpointing:**
   Write `checkpoint_latest.pt`, `checkpoint_best.pt`, and an SQLite row after every epoch:
   ```sql
   CREATE TABLE IF NOT EXISTS epoch_logs (
       run_id TEXT NOT NULL,
       config TEXT NOT NULL,
       dataset TEXT NOT NULL,
       seed INTEGER NOT NULL,
       epoch INTEGER NOT NULL,
       train_loss REAL,
       val_pr_auc REAL,
       val_recall_at_1pct REAL,
       elapsed_sec REAL,
       peak_vram_mb REAL,
       PRIMARY KEY (run_id, epoch)
   );
   ```
6. **Deterministic GPU Runs for Future-Perturbation Invariance:**
   ```python
   import os, torch
   os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
   torch.use_deterministic_algorithms(True)
   ```

---

## 5. Essential Reading Links

- **TGN Paper:** Rossi et al. (2020), *Temporal Graph Networks for Deep Learning on Dynamic Graphs* — [arXiv:2006.10637](https://arxiv.org/abs/2006.10637)
- **PyG Reference:** [`examples/tgn.py`](https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py) · [`TGNMemory` Docs](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.models.TGNMemory.html)
- **Determinism:** [PyTorch Reproducibility Guide](https://pytorch.org/docs/stable/notes/randomness.html)
