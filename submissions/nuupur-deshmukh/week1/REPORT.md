# Week 1 report

All scores are on the validation split. The last 15% of each dataset is locked and was only used for the manifest hash. "±" is half the gap between seeds 42 and 123.

## 1. Leakage traps on D1

I kept the model and its settings fixed and changed only the leak. The clean pipeline uses raw features plus causal rolling features.

![D1 leakage chart](figures/d1_leakage.png)

| Pipeline | PR-AUC | Inflation | LeakageGuard |
| --- | --- | --- | --- |
| Clean | 0.0265 ± 0.0059 | | passes all 4 checks |
| Trap 1: random split | 0.0097 ± 0.0033 | -0.0168 | caught by the split order check |
| Trap 2: update before predict | 1.0000 ± 0.0000 | +0.9735 | caught by the pre-forward check |
| Trap 3: full-timeline stats | 0.7107 ± 0.1116 | +0.6842 | caught by the future perturbation check |

The fraud rate in validation is 0.0007, which is what a random model would score. With shuffled labels the clean pipeline drops to 0.0020.

**Trap 2** gives a perfect score because the sender's fraud count already includes the event being scored. In validation, 17 rows have a sender fraud count above zero, and they are exactly the 17 frauds. The model only has to read the answer. With the same counters updated after the prediction, PR-AUC is 0.0672.

**Trap 3** uses each node's fraud rate over the whole period, so validation labels end up in the features. 107 validation rows have a sender with a fraud rate above zero, and all 17 frauds are among them. The fraud rates alone give 0.6148. Degree and PageRank alone give 0.0673, so most of the damage comes from the labels.

**Trap 1** did not inflate the score here. I expected it to, so I repeated it with 10 seeds. The mean was 0.0463 with the time split and 0.0225 with the random split. On D3 both were about 0.081. I think this is because a ban or dropout is always the user's last event in the validation data I checked, so there is one positive per user and a random split puts no near copy of it in train. My rolling features are also still causal in this test, so only the split leaks. The split is still wrong, because the model trains on events from after the ones it is scored on, and the guard rejects it.

D1 has only 17 validation frauds, so one or two events can move PR-AUC a lot. Small gaps on D1 should not be trusted.

## 2. Baselines

The full table is in [LEADERBOARD.md](LEADERBOARD.md). Runs that have not finished are marked pending there.

On D4, Config B clearly beats Config A: 0.8666 ± 0.0012 against 0.0394 ± 0.0003. Almost all of the gain comes from the features. With Config A's settings the same features already reach 0.8589, and the 50 Optuna trials add less than 0.01.

D1: Config B pending. D2 and D3: pending.

## 3. Which rolling features helped Config B

On D4, rolling features make up 35% of Config B's split gain. The strongest is `src_log_recency` (14%), the time since the sender was last active. After that come `src_in_7d`, `dst_in_7d`, `dst_burstiness` and `src_surge` with 2 to 3% each. This fits how the rings work, since a mule sends money on within minutes of receiving it. The payment amount has the largest gain overall, but Config A has the amount too and only gets 0.0394. The amount is useful once the model also knows the timing.

D3 (MOOC): pending.

## 4. Where GraphSAGE falls short

On D4, GraphSAGE gets 0.1340 ± 0.0059. That is better than raw features (0.0394) but far below Config B (0.8666). I see three reasons.

- The graph has no time in it. A mule that forwards money in five minutes looks the same as an account that does it a month later.
- The graph is frozen at the end of train. It cannot see a burst that happens in validation.
- A node that was not in train has no neighbors and no features, so the model only has the edge itself to go on. D4 has almost no such events, so this has to be checked on D1 to D3.

D1, D2 and D3: pending.

## 5. Limits

- Validation is used for early stopping in all configs and for picking the best of 50 trials in Config B. This makes the scores a bit optimistic, mostly for B.
- D4 is data I generated, so a high score there only shows that the features can find the pattern I planted.
- Runtimes were measured on a laptop on battery with several jobs running at once. They are rough.
