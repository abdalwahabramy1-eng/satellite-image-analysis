from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "gui" / "app.py")


def test_every_page_renders_without_exception():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    for page in ("Classification", "Segmentation", "Model information", "Evaluation and performance", "Dashboard"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page} raised {app.exception}"
