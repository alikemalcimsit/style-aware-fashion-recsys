## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| LightGCN | 0.0063 | 0.0303 | 0.0191 | 0.1164 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.0061 | 0.0289 | 0.0186 | 0.1238 |
| MM-LightGCN (both) | 0.0031 | 0.0129 | 0.0084 | 0.1131 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| LightGCN | 0.0325 | 0.0202 | 0.0009 | 0.0004 | 0.0000 | 0.0000 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.0307 | 0.0196 | 0.0009 | 0.0004 | 0.0070 | 0.0020 |
| MM-LightGCN (both) | 0.0139 | 0.0088 | 0.0000 | 0.0000 | 0.0019 | 0.0013 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| LightGCN | 0.9980 | 0.0020 | 0.0000 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.9148 | 0.0019 | 0.0833 |
| MM-LightGCN (both) | 0.5383 | 0.0000 | 0.4617 |
