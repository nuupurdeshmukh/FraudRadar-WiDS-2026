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

**Trap 1** did not inflate the score here. I expected it to, so I repeated it with 10 seeds. The mean was 0.0463 with the time split and 0.0225 with the random split. On D3 both were about 0.081. On D4 it did inflate the score, from 0.8565 to 0.9612, in all 10 seeds. I think this is because a ban or dropout is always the user's last event in the validation data I checked, so there is one positive per user and a random split puts no near copy of it in train. On D4 a ring has 8 to 16 edges, so a random split puts parts of the same ring in both train and validation. My rolling features are also still causal in this test, so only the split leaks. The split is still wrong, because the model trains on events from after the ones it is scored on, and the guard rejects it.

D1 has only 17 validation frauds, so one or two events can move PR-AUC a lot. Small gaps on D1 should not be trusted.

## 2. Baselines

Validation PR-AUC. Recall@1%, seen and unseen scores and runtimes are in [LEADERBOARD.md](LEADERBOARD.md).

| Data | Config A | Config B | Config C |
| --- | --- | --- | --- |
| D1 | 0.0427 ± 0.0276 | 0.1539 ± 0.0250 | 0.0300 ± 0.0055 |
| D2 | 0.0016 ± 0.0006 | 0.0160 ± 0.0021 | 0.0013 ± 0.0000 |
| D3 | 0.0153 ± 0.0001 | 0.0981 ± 0.0002 | 0.0201 ± 0.0013 |
| D4 | 0.0394 ± 0.0003 | 0.8666 ± 0.0012 | 0.1340 ± 0.0059 |

Config B has the best mean on all four datasets, but the wins are not equally solid.

On D4, Config B clearly beats Config A: 0.8666 ± 0.0012 against 0.0394 ± 0.0003. Almost all of the gain comes from the features. With Config A's settings the same features already reach 0.8589, and the 50 Optuna trials add less than 0.01.

On D1, Config B gets 0.1539 ± 0.0250 and Config A gets 0.0427 ± 0.0276, but I don't fully trust this win. With Config A's settings the rolling features get only 0.0265, which is below Config A. The whole gain appears after picking the best of 50 trials on 17 frauds, so part of it is probably luck. Config B also finds almost nothing on seen nodes (0.0005). Its score comes from the 11 frauds that involve new nodes.

On D3, Config B gets 0.0981 ± 0.0002 and Config A gets 0.0153 ± 0.0001. The features alone give 0.0797, so this win is mostly from the features.

D2 looks like D1. Config B gets 0.0160 ± 0.0021 and Config A gets 0.0016 ± 0.0006, but with Config A's settings the rolling features get only 0.0015. The gain comes from the tuning, with 82 frauds in validation. One of the two best models stopped after 2 trees, so I would not trust it much either. The fraud rate there is 0.0008, so Config A is close to random.

## 3. Which rolling features helped Config B

On D4, rolling features make up 35% of Config B's split gain. The strongest is `src_log_recency` (14%), the time since the sender was last active. After that come `src_in_7d`, `dst_in_7d`, `dst_burstiness` and `src_surge` with 2 to 3% each. This fits how the rings work, since a mule sends money on within minutes of receiving it. The payment amount has the largest gain overall, but Config A has the amount too and only gets 0.0394. The amount is useful once the model also knows the timing.

On D1, rolling features make up 58% of the split gain, led by `src_out_7d` (10%) and `dst_in_7d` (7%). Since they did not help before tuning, I would not read much into that order.

On D3 (MOOC), rolling features make up 74% of the split gain. The top three are `src_out_7d` (26%), `src_log_recency` (24%) and `src_burstiness` (9%). All three describe the student and not the course: how active they were this week, how long they were away and how uneven their activity is. That makes sense for spotting dropouts, and the 4 raw features say little about it.

On D2 they make up 58%, led by `src_out_7d` (14%) and `src_burstiness` (13%). As on D1, they did not help before tuning.

## 4. Where GraphSAGE falls short

On D4, GraphSAGE gets 0.1340 ± 0.0059. That is better than raw features (0.0394) but far below Config B (0.8666). I see three reasons.

- The graph has no time in it. A mule that forwards money in five minutes looks the same as an account that does it a month later.
- The graph is frozen at the end of train. It cannot see a burst that happens in validation.
- A node that was not in train has no neighbors and no features, so the model only has the edge itself to go on. D4 has almost no such events, so it does not explain the D4 result.

On D3, GraphSAGE gets 0.0201 ± 0.0013, a little above raw features (0.0153) and far below Config B (0.0981). The fraud rate there is 0.0083, so A and C are both weak. On unseen nodes GraphSAGE gets 0.0306 and Config B gets 0.2171.

On D1 it gets 0.0300 ± 0.0055, which is within the seed spread of Config A, so I count that as a tie. On unseen nodes it gets 0.0586 and Config B gets 0.2406.

On D2 it gets 0.0013, which is a tie with Config A and close to the fraud rate.

## 5. Limits

- Validation is used for early stopping in all configs and for picking the best of 50 trials in Config B. This makes the scores a bit optimistic, mostly for B.
- D4 is data I generated, so a high score there only shows that the features can find the pattern I planted.
- Runtimes were measured on a laptop on battery with several jobs running at once. They are rough.
