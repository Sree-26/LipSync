import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["Home", "Upload Video", "Live Lip Reading", "Quality Analysis", "Results", "Research", "About"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.session_state["page"] = page
    at.run()
    assert not at.exception, at.exception
