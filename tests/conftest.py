import pytest

from hmrec.config import DataConfig
from hmrec.data.split import make_splits
from hmrec.data.synthetic import make_synthetic


@pytest.fixture(scope="session")
def synthetic():
    return make_synthetic(n_users=500, n_items=300, seed=1)


@pytest.fixture(scope="session")
def splits(synthetic):
    tx, _ = synthetic
    cfg = DataConfig(train_weeks=12, min_user_purchases=3, max_users=None, long_tail_max=3)
    return make_splits(tx, cfg)
