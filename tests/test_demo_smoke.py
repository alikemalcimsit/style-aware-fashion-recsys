"""End-to-end smoke test of the Streamlit demo; runs only when real data and checkpoints exist."""
import pytest

from hmrec.config import PROCESSED_DIR, RESULTS_DIR

needs_data = pytest.mark.skipif(
    not (PROCESSED_DIR / "test_catalog").exists()
    or not (RESULTS_DIR / "checkpoints" / "lightgcn_catalog.npz").exists(),
    reason="needs prepared data and trained checkpoints")
APP = "../demo/app.py"


@needs_data
def test_hybrid_shows_one_new_arrival_and_like_updates_list():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP, default_timeout=300).run()
    assert not app.exception
    recommended = [c.value for c in app.caption
                   if c.value.startswith("**") and "Ertesi hafta aldı" not in c.value]
    new_arrivals = [c for c in recommended if "🆕" in c]
    assert len(new_arrivals) == 1      # default: one slot reserved for a never-sold item

    next(b for b in app.button if b.label == "👍").click().run()

    assert not app.exception
    assert any("1 beğeni" in s.value for s in app.subheader)


@needs_data
def test_every_model_renders():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP, default_timeout=300).run()
    for label in app.sidebar.selectbox[0].options:
        app.sidebar.selectbox[0].select(label).run()
        assert not app.exception, label
