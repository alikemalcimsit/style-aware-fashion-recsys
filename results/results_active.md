## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| Popularity | 0.0060 | 0.0238 | 0.0161 | 0.0003 |
| ItemKNN | 0.0056 | 0.0252 | 0.0160 | 0.7977 |
| CLIP-KNN (both) | 0.0031 | 0.0150 | 0.0101 | 0.4065 |
| LightGCN | 0.0061 | 0.0288 | 0.0177 | 0.3274 |
| Hybrid (LightGCN + CLIP, 0 cold slots) | 0.0061 | 0.0288 | 0.0177 | 0.3274 |
| MM-LightGCN (both) | 0.0054 | 0.0248 | 0.0151 | 0.2611 |
| MM-LightGCN (text) | 0.0060 | 0.0274 | 0.0169 | 0.2759 |
| MM-LightGCN (both, no dropout) | 0.0052 | 0.0253 | 0.0154 | 0.2893 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| Popularity | 0.0260 | 0.0173 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ItemKNN | 0.0263 | 0.0163 | 0.0139 | 0.0099 | 0.0000 | 0.0000 |
| CLIP-KNN (both) | 0.0158 | 0.0105 | 0.0063 | 0.0032 | 0.0043 | 0.0021 |
| LightGCN | 0.0308 | 0.0189 | 0.0009 | 0.0003 | 0.0000 | 0.0000 |
| Hybrid (LightGCN + CLIP, 0 cold slots) | 0.0308 | 0.0189 | 0.0009 | 0.0003 | 0.0000 | 0.0000 |
| MM-LightGCN (both) | 0.0265 | 0.0160 | 0.0000 | 0.0000 | 0.0049 | 0.0021 |
| MM-LightGCN (text) | 0.0292 | 0.0177 | 0.0000 | 0.0000 | 0.0046 | 0.0027 |
| MM-LightGCN (both, no dropout) | 0.0270 | 0.0163 | 0.0000 | 0.0000 | 0.0034 | 0.0014 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| Popularity | 1.0000 | 0.0000 | 0.0000 |
| ItemKNN | 0.6125 | 0.3875 | 0.0000 |
| CLIP-KNN (both) | 0.8055 | 0.1773 | 0.0172 |
| LightGCN | 0.9978 | 0.0022 | 0.0000 |
| Hybrid (LightGCN + CLIP, 0 cold slots) | 0.9978 | 0.0022 | 0.0000 |
| MM-LightGCN (both) | 0.9511 | 0.0009 | 0.0480 |
| MM-LightGCN (text) | 0.9641 | 0.0011 | 0.0348 |
| MM-LightGCN (both, no dropout) | 0.8527 | 0.0009 | 0.1464 |
