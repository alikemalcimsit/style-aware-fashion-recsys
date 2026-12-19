## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| Repurchase + Popular | 0.0130 | 0.0651 | 0.0478 | 0.1936 |
| Hybrid (Repurchase + CLIP, 1 cold slots) | 0.0126 | 0.0635 | 0.0472 | 0.1999 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| Repurchase + Popular | 0.0697 | 0.0507 | 0.0094 | 0.0042 | 0.0000 | 0.0000 |
| Hybrid (Repurchase + CLIP, 1 cold slots) | 0.0676 | 0.0500 | 0.0092 | 0.0040 | 0.0070 | 0.0020 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| Repurchase + Popular | 0.9861 | 0.0139 | 0.0000 |
| Hybrid (Repurchase + CLIP, 1 cold slots) | 0.9037 | 0.0129 | 0.0833 |
