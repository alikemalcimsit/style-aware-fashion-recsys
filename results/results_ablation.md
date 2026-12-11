## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| MM-LightGCN (both, no dropout) | 0.0060 | 0.0284 | 0.0175 | 0.3127 |
| MM-LightGCN (image) | 0.0055 | 0.0247 | 0.0153 | 0.2518 |
| MM-LightGCN (text) | 0.0059 | 0.0265 | 0.0165 | 0.2677 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| MM-LightGCN (both, no dropout) | 0.0303 | 0.0184 | 0.0000 | 0.0000 | 0.0033 | 0.0020 |
| MM-LightGCN (image) | 0.0266 | 0.0163 | 0.0000 | 0.0000 | 0.0028 | 0.0010 |
| MM-LightGCN (text) | 0.0283 | 0.0175 | 0.0004 | 0.0001 | 0.0040 | 0.0019 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| MM-LightGCN (both, no dropout) | 0.9128 | 0.0014 | 0.0858 |
| MM-LightGCN (image) | 0.9804 | 0.0009 | 0.0187 |
| MM-LightGCN (text) | 0.9811 | 0.0010 | 0.0178 |
