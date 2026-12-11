## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| Popularity | 0.0060 | 0.0238 | 0.0161 | 0.0003 |
| ItemKNN | 0.0056 | 0.0252 | 0.0160 | 0.8122 |
| LightGCN | 0.0062 | 0.0303 | 0.0187 | 0.3251 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| Popularity | 0.0260 | 0.0173 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ItemKNN | 0.0263 | 0.0163 | 0.0137 | 0.0097 | 0.0000 | 0.0000 |
| LightGCN | 0.0326 | 0.0199 | 0.0004 | 0.0002 | 0.0000 | 0.0000 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| Popularity | 1.0000 | 0.0000 | 0.0000 |
| ItemKNN | 0.6125 | 0.3875 | 0.0000 |
| LightGCN | 0.9978 | 0.0022 | 0.0000 |
