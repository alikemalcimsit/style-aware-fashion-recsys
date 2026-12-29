"""API smoke test on the real data; skipped when the prepared data or checkpoint is missing."""
import pytest

from hmrec.config import PROCESSED_DIR, RESULTS_DIR

needs_data = pytest.mark.skipif(
    not (PROCESSED_DIR / "test_catalog").exists()
    or not (RESULTS_DIR / "checkpoints" / "lightgcn_catalog.npz").exists(),
    reason="needs prepared data and trained checkpoints")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.server import app
    return TestClient(app)


@needs_data
def test_recommend_returns_twelve_items_with_one_new_arrival(client):
    user = client.get("/customers?limit=1").json()[0]["user"]
    body = client.post("/recommend", json={"user": user}).json()
    assert len(body["items"]) == 12
    assert sum(item["is_new"] for item in body["items"]) == 1
    assert all(item["reason"] for item in body["items"])


@needs_data
def test_disliked_item_disappears_and_bad_input_is_rejected(client):
    user = client.get("/customers?limit=1").json()[0]["user"]
    first = client.post("/recommend", json={"user": user}).json()["items"][0]["item"]
    after = client.post("/recommend", json={"user": user, "disliked": [first]}).json()
    assert first not in [item["item"] for item in after["items"]]
    assert client.post("/recommend", json={"user": user, "model": "nope"}).status_code == 400
    assert client.post("/recommend", json={"user": user, "cold_slots": 9}).status_code == 422
