## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| Popularity | 0.0060 | 0.0238 | 0.0161 | 0.0001 |
| ItemKNN | 0.0056 | 0.0252 | 0.0159 | 0.2837 |
| CLIP-KNN (both) | 0.0031 | 0.0148 | 0.0101 | 0.1467 |
| LightGCN | 0.0061 | 0.0297 | 0.0188 | 0.1173 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.0059 | 0.0287 | 0.0185 | 0.1251 |
| MM-LightGCN (both) | 0.0037 | 0.0168 | 0.0109 | 0.1855 |
| MM-LightGCN (text) | 0.0047 | 0.0214 | 0.0136 | 0.1751 |
| MM-LightGCN (both, no dropout) | 0.0009 | 0.0035 | 0.0024 | 0.1241 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| Popularity | 0.0260 | 0.0173 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ItemKNN | 0.0263 | 0.0162 | 0.0141 | 0.0099 | 0.0000 | 0.0000 |
| CLIP-KNN (both) | 0.0156 | 0.0104 | 0.0063 | 0.0032 | 0.0043 | 0.0021 |
| LightGCN | 0.0318 | 0.0200 | 0.0017 | 0.0007 | 0.0000 | 0.0000 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.0305 | 0.0195 | 0.0017 | 0.0007 | 0.0070 | 0.0020 |
| MM-LightGCN (both) | 0.0178 | 0.0115 | 0.0000 | 0.0000 | 0.0038 | 0.0014 |
| MM-LightGCN (text) | 0.0230 | 0.0144 | 0.0004 | 0.0001 | 0.0014 | 0.0005 |
| MM-LightGCN (both, no dropout) | 0.0037 | 0.0025 | 0.0000 | 0.0000 | 0.0015 | 0.0008 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| Popularity | 1.0000 | 0.0000 | 0.0000 |
| ItemKNN | 0.6124 | 0.3876 | 0.0000 |
| CLIP-KNN (both) | 0.7964 | 0.1748 | 0.0288 |
| LightGCN | 0.9978 | 0.0022 | 0.0000 |
| Hybrid (LightGCN + CLIP, 1 cold slots) | 0.9146 | 0.0021 | 0.0833 |
| MM-LightGCN (both) | 0.5914 | 0.0002 | 0.4084 |
| MM-LightGCN (text) | 0.7243 | 0.0003 | 0.2754 |
| MM-LightGCN (both, no dropout) | 0.1524 | 0.0000 | 0.8476 |
