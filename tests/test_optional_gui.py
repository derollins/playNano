"""Tests that playNano works without the GUI's optional dependency, PySide6."""

import subprocess
import sys
import textwrap
from argparse import Namespace
from pathlib import Path

import pytest

import playnano.cli.actions as actions
from playnano.cli import entrypoint
from playnano.cli.handlers import handle_play

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = None

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

# Makes "import PySide6" fail in this process, as if it were not installed.
BLOCK_PYSIDE6 = "import sys\nsys.modules['PySide6'] = None\n"


def run_without_pyside6(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a new Python process in which PySide6 cannot be imported."""
    return subprocess.run(
        [sys.executable, "-c", BLOCK_PYSIDE6 + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPOSITORY_ROOT,
    )


@pytest.mark.skipif(tomllib is None, reason="tomllib needs Python 3.11")
def test_pyside6_is_only_in_the_gui_extra():
    """PySide6 is not a core dependency; the gui, dev and docs extras bring it in."""
    project = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text())["project"]
    assert not any(
        requirement.lower().startswith("pyside6")
        for requirement in project["dependencies"]
    )
    extras = project["optional-dependencies"]
    assert any(requirement.startswith("PySide6") for requirement in extras["gui"])
    assert any("gui" in requirement for requirement in extras["dev"])
    assert any("gui" in requirement for requirement in extras["docs"])
    assert any("gui" in requirement for requirement in extras["all"])


def test_cli_imports_without_pyside6():
    """The CLI, processing and analysis import, and never import PySide6."""
    result = run_without_pyside6(
        """
        import playnano
        import playnano.cli.entrypoint
        import playnano.cli.handlers
        from playnano.processing.pipeline import ProcessingPipeline
        from playnano.analysis.pipeline import AnalysisPipeline
        loaded = [name for name in sys.modules if name.startswith("PySide6.")]
        assert not loaded, loaded
        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_process_command_runs_without_pyside6(resource_path, tmp_path):
    """``playnano process`` loads, processes and exports with no GUI installed."""
    input_file = resource_path / "sample_0.h5-jpk"
    result = run_without_pyside6(
        f"""
        sys.argv = [
            "playnano", "process", {str(input_file)!r},
            "--processing", "remove_plane",
            "--export", "npz",
            "--output-folder", {str(tmp_path)!r},
        ]
        from playnano.cli.entrypoint import main
        main()
        """
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.glob("*.npz"))


def test_play_command_without_pyside6_says_how_to_install(tmp_path):
    """``playnano play`` exits with status 1 and the install command."""
    result = run_without_pyside6(
        f"""
        sys.argv = ["playnano", "play", {str(tmp_path)!r}]
        from playnano.cli.entrypoint import main
        main()
        """
    )
    assert result.returncode == 1
    assert 'pip install "playnano[gui]"' in result.stderr + result.stdout


def test_play_pipeline_mode_checks_for_the_gui_before_loading(monkeypatch):
    """Without PySide6, play_pipeline_mode raises before it loads anything."""
    monkeypatch.setitem(sys.modules, "PySide6", None)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("the file was loaded before the GUI check")

    monkeypatch.setattr(actions.AFMImageStack, "load_data", fail_if_called)
    with pytest.raises(ImportError, match=r'pip install "playnano\[gui\]"'):
        actions.play_pipeline_mode(
            "file.h5-jpk", "height_trace", None, None, None, None, None, None
        )


def test_handle_play_without_pyside6_logs_the_install_command(
    monkeypatch, tmp_path, caplog
):
    """The play handler logs the install command and exits with status 1."""
    monkeypatch.setitem(sys.modules, "PySide6", None)
    args = Namespace(
        input_file=str(tmp_path),
        channel="height_trace",
        processing=None,
        processing_file=None,
        output_folder=None,
        output_name=None,
        scale_bar_nm=None,
        zmin="auto",
        zmax="auto",
        cmap="afm_brown",
        fps=None,
        square_pixels=False,
    )
    with pytest.raises(SystemExit) as exit_info:
        handle_play(args)
    assert exit_info.value.code == 1
    assert 'pip install "playnano[gui]"' in caplog.text


@pytest.mark.parametrize("installed", [True, False])
def test_help_gives_the_install_command_only_without_the_gui(
    monkeypatch, capsys, installed
):
    """``--help`` and ``play --help`` give the install command only without the GUI."""
    monkeypatch.setattr(entrypoint, "gui_installed", lambda: installed)
    for argv in (["playnano", "--help"], ["playnano", "play", "--help"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exit_info:
            entrypoint.main()
        assert exit_info.value.code == 0
        help_text = " ".join(capsys.readouterr().out.split())
        mentions_install = 'pip install "playnano[gui]"' in help_text
        assert mentions_install is not installed, argv


def test_gui_installed_matches_whether_pyside6_can_be_found():
    """``gui_installed`` looks PySide6 up without importing Qt."""
    from importlib.util import find_spec

    assert entrypoint.gui_installed() is (find_spec("PySide6") is not None)
