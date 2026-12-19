## Overall

| Model | P@12 | R@12 | NDCG@12 | Coverage@12 |
|---|---|---|---|---|
| Repurchase + Popular | 0.0130 | 0.0650 | 0.0478 | 0.5442 |
| Hybrid (Repurchase + CLIP, 2 cold slots) | 0.0122 | 0.0618 | 0.0467 | 0.5316 |

## Recall@12 / NDCG@12 by item group

| Model | warm R | warm NDCG | long_tail R | long_tail NDCG | cold R | cold NDCG |
|---|---|---|---|---|---|---|
| Repurchase + Popular | 0.0696 | 0.0507 | 0.0094 | 0.0041 | 0.0000 | 0.0000 |
| Hybrid (Repurchase + CLIP, 2 cold slots) | 0.0653 | 0.0491 | 0.0092 | 0.0041 | 0.0172 | 0.0050 |

## Share of recommended slots (top-12) by item group

| Model | warm | long_tail | cold |
|---|---|---|---|
| Repurchase + Popular | 0.9862 | 0.0138 | 0.0000 |
| Hybrid (Repurchase + CLIP, 2 cold slots) | 0.8214 | 0.0120 | 0.1667 |
