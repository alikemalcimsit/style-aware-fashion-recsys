## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| LightGCN | 0.0064 | 0.0307 | 0.0194 | 0.1172 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.0062 | 0.0298 | 0.0191 | 0.1246 |
| MM-LightGCN (both) | 0.0037 | 0.0174 | 0.0114 | 0.1758 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| LightGCN | 0.0330 | 0.0205 | 0.0017 | 0.0008 | 0.0000 | 0.0000 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.0317 | 0.0201 | 0.0017 | 0.0008 | 0.0070 | 0.0020 |
| MM-LightGCN (both) | 0.0187 | 0.0120 | 0.0004 | 0.0004 | 0.0004 | 0.0001 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| LightGCN | 0.9978 | 0.0022 | 0.0000 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.9146 | 0.0021 | 0.0833 |
| MM-LightGCN (both) | 0.5719 | 0.0002 | 0.4279 |
