"""End-to-end smoke test of the Streamlit demo; runs only when real data and checkpoints exist."""
import pytest

from hmrec.config import PROCESSED_DIR, RESULTS_DIR

needs_data = pytest.mark.skipif(
    not (PROCESSED_DIR / "test").exists()
    or not (RESULTS_DIR / "checkpoints" / "mm-both.npz").exists(),
    reason="needs prepared data and trained checkpoints")


@needs_data
def test_demo_renders_and_like_updates_list():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("../demo/app.py", default_timeout=300).run()
    assert not app.exception
    assert any("Recommended for you" in s.value for s in app.subheader)

    like = next(b for b in app.button if b.label == "👍")
    like.click().run()

    assert not app.exception
    assert any("1 likes" in s.value for s in app.subheader)
