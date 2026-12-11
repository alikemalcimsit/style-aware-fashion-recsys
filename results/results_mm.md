## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| CLIP-KNN (both) | 0.0031 | 0.0150 | 0.0101 | 0.4137 |
| MM-LightGCN (both) | 0.0060 | 0.0271 | 0.0167 | 0.2736 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| CLIP-KNN (both) | 0.0158 | 0.0105 | 0.0063 | 0.0032 | 0.0043 | 0.0021 |
| MM-LightGCN (both) | 0.0290 | 0.0177 | 0.0004 | 0.0002 | 0.0036 | 0.0016 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| CLIP-KNN (both) | 0.8057 | 0.1774 | 0.0170 |
| MM-LightGCN (both) | 0.9797 | 0.0010 | 0.0193 |
