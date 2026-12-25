# Validation leaderboard

Mean of seeds 42 and 123, ± half the gap between them. Validation split only.

| Data | Config | PR-AUC | Recall@1% | Seen PR-AUC | Unseen PR-AUC | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | A: raw features | 0.0427 ± 0.0276 | 0.1471 ± 0.0294 | 0.0008 ± 0.0001 | 0.0797 ± 0.0453 | 26 |
| D1 | B: rolling + Optuna | 0.1539 ± 0.0250 | 0.2059 ± 0.0294 | 0.0005 ± 0.0001 | 0.2406 ± 0.0373 | 455 |
| D1 | C: static GraphSAGE | 0.0300 ± 0.0055 | 0.1471 ± 0.0294 | 0.0047 ± 0.0006 | 0.0586 ± 0.0093 | 41 |
| D2 | A: raw features | 0.0016 ± 0.0006 | 0.0244 ± 0.0000 | 0.0016 ± 0.0007 | 0.0015 ± 0.0000 | 5 |
| D2 | B: rolling + Optuna | 0.0160 ± 0.0021 | 0.0366 ± 0.0122 | 0.0160 ± 0.0017 | 0.1727 ± 0.1676 | 181 |
| D2 | C: static GraphSAGE | 0.0013 ± 0.0000 | 0.0183 ± 0.0183 | 0.0014 ± 0.0001 | 0.0020 ± 0.0001 | 315 |
| D3 | A: raw features | 0.0153 ± 0.0001 | 0.0137 ± 0.0000 | 0.0114 ± 0.0001 | 0.0476 ± 0.0002 | 1 |
| D3 | B: rolling + Optuna | 0.0981 ± 0.0002 | 0.1961 ± 0.0039 | 0.0565 ± 0.0003 | 0.2171 ± 0.0038 | 138 |
| D3 | C: static GraphSAGE | 0.0201 ± 0.0013 | 0.0461 ± 0.0029 | 0.0192 ± 0.0009 | 0.0306 ± 0.0050 | 265 |
| D4 | A: raw features | 0.0394 ± 0.0003 | 0.0421 ± 0.0028 | 0.0394 ± 0.0003 | n/a | 0 |
| D4 | B: rolling + Optuna | 0.8666 ± 0.0012 | 0.8736 ± 0.0028 | 0.8666 ± 0.0012 | n/a | 154 |
| D4 | C: static GraphSAGE | 0.1340 ± 0.0059 | 0.2247 ± 0.0056 | 0.1340 ± 0.0059 | n/a | 305 |

n/a means that group has no fraud in validation, so PR-AUC is undefined.

## Feature gain and tuning gain (PR-AUC)

| Data | A | B features, A settings | B tuned |
| --- | --- | --- | --- |
| D1 | 0.0427 ± 0.0276 | 0.0265 ± 0.0059 | 0.1539 ± 0.0250 |
| D2 | 0.0016 ± 0.0006 | 0.0015 ± 0.0003 | 0.0160 ± 0.0021 |
| D3 | 0.0153 ± 0.0001 | 0.0797 ± 0.0020 | 0.0981 ± 0.0002 |
| D4 | 0.0394 ± 0.0003 | 0.8589 ± 0.0001 | 0.8666 ± 0.0012 |

## Share of Config B's split gain from rolling features

| Data | All rolling | Top five |
| --- | --- | --- |
| D1 | 58% | src_out_7d (10%), dst_in_7d (7%), dst_log_recency (6%), dst_burstiness (6%), src_log_recency (5%) |
| D2 | 58% | src_out_7d (14%), src_burstiness (13%), dst_log_recency (8%), pair_count (7%), dst_surge (3%) |
| D3 | 74% | src_out_7d (26%), src_log_recency (24%), src_burstiness (9%), dst_in_7d (2%), src_unique_dst_24h (2%) |
| D4 | 35% | src_log_recency (14%), src_in_7d (3%), dst_in_7d (2%), dst_burstiness (2%), src_surge (2%) |
