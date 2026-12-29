"""Smoke test for the optional Streamlit research demo."""
from streamlit.testing.v1 import AppTest


def test_streamlit_demo_renders_core_sections():
    app = AppTest.from_file("demo/app.py", default_timeout=90).run()
    assert not app.exception
    rendered = "\n".join(element.value for element in app.title)
    assert "Suitability-aware portfolio research demo" in rendered
    assert any("Investor profile classification" in element.value for element in app.subheader)
    assert any("Compare portfolio construction methods" in element.value for element in app.subheader)
