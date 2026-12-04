"""Run the Python example in README.md, so it keeps working."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests" / "resources" / "sample_0.h5-jpk"


def _readme_python_blocks() -> list[str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def test_readme_has_one_python_example():
    """The README's Python example is the one this module runs."""
    assert len(_readme_python_blocks()) == 1


@pytest.mark.filterwarnings("ignore")
def test_readme_python_example_runs(tmp_path, monkeypatch, capsys):
    """The example finds the three particles of the sample file and tracks each."""
    code = _readme_python_blocks()[0]
    assert "tests/resources/sample_0.h5-jpk" in code
    code = code.replace("tests/resources/sample_0.h5-jpk", SAMPLE.as_posix())
    monkeypatch.chdir(tmp_path)  # the example writes results/analysis.json

    namespace: dict = {}
    exec(compile(code, "README.md", "exec"), namespace)  # noqa: S102

    record = namespace["record"]
    features = record["analysis"]["step_1_feature_detection"]["features_per_frame"]
    tracks = record["analysis"]["step_2_particle_tracking"]["tracks"]
    # The example file shows three particles in all four frames; the README's
    # settings are chosen to find exactly those. If this fails, a change has
    # altered detection or tracking results: check the example's output.
    assert [len(frame) for frame in features] == [3, 3, 3, 3]
    assert [t["frames"] for t in tracks] == [[0, 1, 2, 3]] * 3
    assert (tmp_path / "results" / "analysis.json").is_file()
    assert "tracks" in capsys.readouterr().out
