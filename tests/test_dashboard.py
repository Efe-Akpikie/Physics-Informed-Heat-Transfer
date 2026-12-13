"""Execute every Streamlit tab and controls without launching a web server."""
from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_dashboard_with_or_without_artifacts():
    app = AppTest.from_file('app.py', default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 4
    if (Path('results/default') / 'report.json').exists():
        app.slider(key='sim_time').set_value(.731).run()
        assert not app.exception
        app.slider(key='sim_position').set_value(.223).run()
        assert not app.exception
