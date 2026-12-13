"""Read the research page and verify that an explicit submission trains once."""

import json

from streamlit.testing.v1 import AppTest


def test_paper_and_explicit_experiment(tmp_path, monkeypatch):
    # Isolate this tiny run from the actual saved research collection.
    import dashboard.artifacts as artifacts
    import dashboard.controls as controls
    import dashboard.paper as paper

    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    monkeypatch.setattr(controls, "ROOT", tmp_path)
    monkeypatch.setattr(paper, "ROOT", tmp_path)
    monkeypatch.setattr(paper, "available_runs", lambda: artifacts.available_runs(tmp_path))

    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 0
    assert app.title[0].value == "Learning how heat moves"
    assert len(app.code) == 3

    budget = next(widget for widget in app.number_input if widget.label == "Maximum gradient updates")
    budget.set_value(100)
    app.button[0].click().run(timeout=60)
    assert not app.exception
    reports = list(tmp_path.rglob("report.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text())["config"]["strategy"] == "gd"

    before = reports[0].stat().st_mtime_ns
    app.radio(key="comparison_axis").set_value("Elapsed time").run()
    assert not app.exception
    assert reports[0].stat().st_mtime_ns == before

    # Compare both methods in one submission and retain the first experiment.
    app.selectbox(key="study").set_value("GD versus SGD").run()
    app.button[0].click().run(timeout=60)
    assert not app.exception
    reports = list(tmp_path.rglob("report.json"))
    assert len(reports) == 3
    methods = [json.loads(path.read_text())["config"]["strategy"] for path in reports]
    assert methods.count("gd") == 2
    assert methods.count("sgd") == 1

    # A different investigation must change the manufactured data, not merely
    # relabel the preceding result or silently start on a widget change.
    app.selectbox(key="study").set_value("Measurement noise").run()
    levels = next(widget for widget in app.multiselect if widget.label == "Noise levels to compare")
    levels.set_value([0.0, 0.10])
    app.button[0].click().run(timeout=60)
    assert not app.exception
    reports = list(tmp_path.rglob("report.json"))
    assert len(reports) == 5
    assert {json.loads(path.read_text())["config"]["noise"] for path in reports} == {0.0, 0.01, 0.10}
