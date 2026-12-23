"""Tests for the provenance files written beside exports."""

import hashlib
import json
import logging
import shlex
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

from playnano.afm_stack import AFMImageStack, _slice_provenance
from playnano.analysis.pipeline import AnalysisPipeline
from playnano.cli import actions, entrypoint
from playnano.cli.utils import parse_analysis_file, parse_processing_file
from playnano.io.export_data import (
    export_bundles,
    save_h5_bundle,
    save_npz_bundle,
    save_ome_tiff_stack,
)
from playnano.io.gif_export import export_gif
from playnano.io.image_sequence_export import export_image_sequence
from playnano.io.loader import load_afm_stack
from playnano.io.provenance import (
    SCHEMA_VERSION,
    build_export_provenance,
    custom_step_names,
    describe_input,
    package_differences,
    read_provenance_file,
    rerun_commands,
    rerun_notes,
    sidecar_path,
    workflow_from_provenance,
    write_provenance_sidecar,
    write_workflow_file,
)
from playnano.io.video_export import export_video
from playnano.processing.pipeline import ProcessingPipeline

RESOURCES = Path(__file__).parent / "resources"
SAMPLE_FILE = RESOURCES / "sample_0.h5-jpk"


def _sha256(path):
    """Return the SHA-256 hash of a whole file, read at once."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json(path):
    """Return the contents of a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_yaml(path):
    """Return the contents of a YAML file."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


#: The step that slicing the fixture's stack to its first three frames records.
FIRST_THREE_FRAMES = {"name": "select_frame_range", "start": 0, "end": 3}


@pytest.fixture
def processed_stack():
    """Return the sample file's first frames, levelled with remove_plane."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:3]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    return stack


def test_gif_export_writes_provenance(processed_stack, tmp_path):
    """Test that a GIF export writes a provenance file describing it."""
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    provenance = _read_yaml(tmp_path / "movie_filtered_provenance.yaml")
    assert provenance["schema_version"] == SCHEMA_VERSION
    assert provenance["input"]["sha256"] == _sha256(SAMPLE_FILE)
    assert provenance["details"]["processing"]["steps"] == json.loads(
        json.dumps(processed_stack.provenance["processing"]["steps"], default=str)
    )
    assert provenance["software"]["playnano"]
    assert provenance["filters"] == [FIRST_THREE_FRAMES, {"name": "remove_plane"}]
    (output,) = provenance["outputs"]
    assert "command_line" not in output
    assert output["file"] == "movie_filtered.gif"
    assert output["sha256"] == _sha256(tmp_path / "movie_filtered.gif")
    assert output["export_settings"]["format"] == "gif"
    assert output["export_settings"]["scale_bar_nm"] == 50
    assert output["data"]["n_frames"] == 3
    assert output["data"]["channel"] == "height_trace"


@pytest.mark.parametrize("video_format", ["avi", "mp4"])
def test_video_export_writes_provenance(processed_stack, tmp_path, video_format):
    """Test that an AVI or MP4 export writes a provenance file with its hash."""
    export_video(
        processed_stack, True, tmp_path, "movie", 50, fmt=video_format, fps=2.0
    )
    provenance = _read_yaml(tmp_path / "movie_filtered_provenance.yaml")
    (output,) = provenance["outputs"]
    assert output["format"] == video_format
    assert output["sha256"] == _sha256(tmp_path / f"movie_filtered.{video_format}")
    assert output["export_settings"]["fps"] == 2.0


def test_image_sequence_writes_provenance_inside_folder(processed_stack, tmp_path):
    """Test that an image sequence's provenance file is inside its folder."""
    export_image_sequence(processed_stack, True, tmp_path, "frames", 50)
    folder = tmp_path / "frames_filtered"
    provenance = _read_yaml(folder / "frames_filtered_provenance.yaml")
    (output,) = provenance["outputs"]
    images = sorted(folder.glob("*.png"))
    assert [entry["file"] for entry in output["files"]] == [i.name for i in images]
    assert output["files"][0]["sha256"] == _sha256(images[0])


def test_bundles_share_one_provenance_file(processed_stack, tmp_path):
    """Test that a multi-format export lists every file in one provenance file."""
    export_bundles(processed_stack, tmp_path, "data", ["tif", "npz", "h5"])
    sidecars = list(tmp_path.glob("*_provenance.yaml"))
    assert sidecars == [tmp_path / "data_filtered_provenance.yaml"]
    outputs = _read_yaml(sidecars[0])["outputs"]
    assert [entry["format"] for entry in outputs] == ["tif", "npz", "h5"]
    assert outputs[0]["sha256"] == _sha256(tmp_path / "data_filtered.ome.tif")


def test_gif_and_bundle_with_same_name_share_provenance(processed_stack, tmp_path):
    """Test that exports with one name and the same data add to one file."""
    export_bundles(processed_stack, tmp_path, "run", ["npz"])
    export_gif(processed_stack, True, tmp_path, "run", 50)
    outputs = _read_yaml(tmp_path / "run_filtered_provenance.yaml")["outputs"]
    assert [entry["file"] for entry in outputs] == [
        "run_filtered.npz",
        "run_filtered.gif",
    ]


def test_exporting_again_replaces_the_entry(processed_stack, tmp_path):
    """Test that exporting the same file twice keeps one entry for it."""
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    export_gif(processed_stack, True, tmp_path, "movie", 20)
    (output,) = _read_yaml(tmp_path / "movie_filtered_provenance.yaml")["outputs"]
    assert output["export_settings"]["scale_bar_nm"] == 20


def test_different_processing_replaces_file_with_warning(
    processed_stack, tmp_path, caplog
):
    """Test that a provenance file for other processing is replaced, with a warning."""
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    ProcessingPipeline(processed_stack).add_filter("zero_mean").run()
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        export_gif(processed_stack, True, tmp_path, "movie", 50)
    assert "Replacing the provenance file" in caplog.text
    provenance = _read_yaml(tmp_path / "movie_filtered_provenance.yaml")
    assert len(provenance["outputs"]) == 1
    assert provenance["filters"][-1] == {"name": "zero_mean"}


def test_missing_input_file_still_writes_provenance(tmp_path, caplog):
    """Test that a stack whose input file is gone gets a provenance file, no hash."""
    stack = AFMImageStack(
        np.random.default_rng(0).random((2, 8, 8)),
        1.0,
        "height",
        tmp_path / "not_there.jpk",
        [{"timestamp": 0.0}, {"timestamp": 0.5}],
    )
    with caplog.at_level(logging.INFO, logger="playnano.io.provenance"):
        export_gif(stack, True, tmp_path, "memory", 0)
    provenance = _read_yaml(tmp_path / "memory_provenance.yaml")
    assert "sha256" not in provenance["input"]
    assert "hash skipped" in provenance["input"]["note"]
    assert "does not exist" in caplog.text
    assert provenance["outputs"][0]["data"]["time_range_s"] == [0.0, 0.5]


def test_folder_input_hashes_each_file():
    """Test that a folder input records each file's name and SHA-256 hash."""
    stack = load_afm_stack(RESOURCES / "jpk_folder_0", channel="height_trace")
    provenance = build_export_provenance(stack, {"format": "gif"})
    files = provenance["input"]["files"]
    first = RESOURCES / "jpk_folder_0" / files[0]["name"]
    assert files[0]["sha256"] == _sha256(first)
    assert provenance["input"]["size_bytes"] == sum(f["size_bytes"] for f in files)


def test_folder_input_hashes_only_frame_files(tmp_path):
    """Test that a folder input hashes its frame files and skips other files."""
    (tmp_path / "frame_000.jpk").write_bytes(b"frame 0")
    (tmp_path / "scan.001").write_bytes(b"frame 1")
    (tmp_path / "notes.txt").write_text("not a frame")
    (tmp_path / "run_filtered.gif").write_bytes(b"an export")
    description = describe_input(tmp_path)
    assert [entry["name"] for entry in description["files"]] == [
        "frame_000.jpk",
        "scan.001",
    ]
    assert description["size_bytes"] == len(b"frame 0") + len(b"frame 1")


def test_folder_without_frames_skips_hash(tmp_path, caplog):
    """Test that a folder with no frame files (a stack made in memory) is not hashed."""
    (tmp_path / "big_unrelated_file.bin").write_bytes(b"x" * 100)
    stack = AFMImageStack(
        data=np.zeros((2, 4, 4)),
        pixel_size_nm=1.0,
        channel="height",
        file_path=tmp_path,
    )
    with caplog.at_level(logging.INFO):
        provenance = build_export_provenance(stack, {"format": "gif"})
    assert "files" not in provenance["input"]
    assert "hash skipped" in provenance["input"]["note"]
    assert "no AFM frame files" in caplog.text


def test_sidecar_path_strips_ome_tif():
    """Test that an OME-TIFF's provenance file drops both extensions."""
    assert sidecar_path("out/a.b.ome.tif") == Path("out/a.b_provenance.yaml")
    assert sidecar_path("out/run.v2.gif") == Path("out/run.v2_provenance.yaml")


def test_write_provenance_sidecar_returns_path(processed_stack, tmp_path):
    """Test that write_provenance_sidecar returns the file it wrote."""
    output = tmp_path / "custom.npy"
    np.save(output, processed_stack.data)
    written = write_provenance_sidecar(output, processed_stack, {"format": "npy"})
    assert written == tmp_path / "custom_provenance.yaml"
    assert _read_yaml(written)["outputs"][0]["sha256"] == _sha256(output)


def test_export_processing_log_matches_export_provenance(processed_stack, tmp_path):
    """Test that the processing log has schema_version, environment and processing."""
    log_path = tmp_path / "logs" / "log.json"
    processed_stack.export_processing_log(log_path)
    log = _read_json(log_path)
    assert log["schema_version"] == SCHEMA_VERSION
    assert log["environment"] == processed_stack.provenance["environment"]
    assert log["processing"]["packages"] == (
        processed_stack.provenance["processing"]["packages"]
    )
    assert log["input"]["sha256"] == _sha256(SAMPLE_FILE)
    assert "outputs" not in log and "export_settings" not in log


def test_provenance_file_starts_with_how_to_rerun(processed_stack, tmp_path):
    """Test that the file opens with comments giving the playnano process command."""
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    text = (tmp_path / "movie_filtered_provenance.yaml").read_text(encoding="utf-8")
    assert text.startswith("# playNano provenance for movie_filtered.gif.")
    assert "--processing-file movie_filtered_provenance.yaml" in text
    assert text.index("filters:") < text.index("outputs:") < text.index("details:")


def test_provenance_file_is_a_processing_file(processed_stack, tmp_path):
    """Test that --processing-file reads a provenance file's steps back in order."""
    ProcessingPipeline(processed_stack).add_filter("remove_plane").add_mask(
        "mask_threshold", threshold=0.5
    ).add_filter("polynomial_flatten", order=2).clear_mask().run()
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    steps = parse_processing_file(str(tmp_path / "movie_filtered_provenance.yaml"))
    assert steps == [
        ("select_frame_range", {"start": 0, "end": 3}),
        ("remove_plane", {}),
        ("mask_threshold", {"threshold": 0.5}),
        ("polynomial_flatten", {"order": 2}),
        ("clear", {}),
    ]


def test_rerun_from_provenance_file_gives_same_data(processed_stack, tmp_path):
    """Test that running the steps read from a provenance file gives the same data."""
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    steps = parse_processing_file(str(tmp_path / "movie_filtered_provenance.yaml"))
    rerun = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:3]
    pipeline = ProcessingPipeline(rerun)
    for name, parameters in steps:
        pipeline.add_filter(name, **parameters)
    pipeline.run()
    np.testing.assert_array_equal(rerun.data, processed_stack.data)


def test_provenance_file_is_an_analysis_file(processed_stack, tmp_path):
    """Test that --analysis-file reads a provenance file's analysis steps back."""
    analysis = AnalysisPipeline()
    analysis.add("count_nonzero")
    analysis.run(processed_stack)
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    path = tmp_path / "movie_filtered_provenance.yaml"
    assert parse_analysis_file(str(path)) == [("count_nonzero", {})]
    assert "results_by_name" not in _read_yaml(path)["details"]["analysis"]


def test_custom_steps_are_left_out_and_named(tmp_path):
    """Test that custom steps are listed but left out of filters."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
    (
        ProcessingPipeline(stack)
        .add_filter("remove_plane")
        .add_filter("my_step", fn=lambda frame: frame + 1.0)
        .run()
    )
    export_gif(stack, True, tmp_path, "movie", 50)
    provenance = _read_yaml(tmp_path / "movie_filtered_provenance.yaml")
    assert provenance["filters"] == [
        {"name": "select_frame_range", "start": 0, "end": 2},
        {"name": "remove_plane"},
    ]
    assert provenance["custom_steps_not_rerun"] == ["my_step"]
    assert custom_step_names(provenance) == ["my_step"]


def test_workflow_from_processing_log(processed_stack, tmp_path):
    """Test that a processing log's steps are written as a processing file."""
    log_path = tmp_path / "log.json"
    processed_stack.export_processing_log(log_path)
    contents = read_provenance_file(log_path)
    assert workflow_from_provenance(contents) == {
        "filters": [FIRST_THREE_FRAMES, {"name": "remove_plane"}]
    }
    workflow_path = write_workflow_file(contents, tmp_path / "steps.yaml")
    assert parse_processing_file(str(workflow_path))[-1] == ("remove_plane", {})


def test_rerun_commands_remake_each_export(processed_stack, tmp_path):
    """Test that the re-run command has the input, channel and export options."""
    export_bundles(processed_stack, tmp_path, "run", ["npz"])
    export_gif(processed_stack, True, tmp_path, "run", 20)
    contents = read_provenance_file(tmp_path / "run_filtered_provenance.yaml")
    (command,) = rerun_commands(contents, "steps.yaml")
    input_path = shlex.quote(str(SAMPLE_FILE.resolve()))
    assert command.startswith(f"playnano process {input_path} ")
    assert "--channel height_trace --processing-file steps.yaml" in command
    assert "--export npz --make-gif" in command
    assert "--scale-bar-nm 20" in command
    assert command.endswith("--output-folder reproduced --output-name run")


def test_reproduce_prints_commands(processed_stack, tmp_path, capsys):
    """Test that playnano reproduce prints the playnano process command."""
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    actions.reproduce_mode(str(tmp_path / "movie_filtered_provenance.yaml"))
    printed = capsys.readouterr().out
    assert "To re-make the processed exports in a folder 'reproduced':" in printed
    assert "playnano process" in printed and "--make-gif" in printed


def test_reproduce_stops_at_custom_steps(tmp_path):
    """Test that playnano reproduce refuses a record with custom steps."""
    path = tmp_path / "x_provenance.yaml"
    path.write_text(
        "filters: []\ndetails:\n  processing:\n    steps:\n"
        "      - {name: my_step, source: custom}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="custom steps.*my_step"):
        actions.reproduce_mode(str(path))


def test_reproduce_writes_workflow_for_processing_log(processed_stack, tmp_path):
    """Test that a processing log gets a workflow file written beside it."""
    log_path = tmp_path / "log.json"
    processed_stack.export_processing_log(log_path)
    actions.reproduce_mode(str(log_path))
    workflow = tmp_path / "log_workflow.yaml"
    assert parse_processing_file(str(workflow))[-1] == ("remove_plane", {})


def test_provenance_can_be_turned_off(processed_stack, tmp_path):
    """Test that write_provenance=False stops every exporter writing the file."""
    export_bundles(processed_stack, tmp_path, "movie", ["npz"], write_provenance=False)
    export_gif(processed_stack, True, tmp_path, "movie", 50, write_provenance=False)
    export_video(
        processed_stack, True, tmp_path, "movie", 50, fmt="avi", write_provenance=False
    )
    export_image_sequence(
        processed_stack, True, tmp_path, "movie", 50, write_provenance=False
    )
    assert not list(tmp_path.rglob("*_provenance.yaml"))


def test_failed_provenance_file_does_not_stop_export(processed_stack, tmp_path, caplog):
    """Test that an error writing the provenance file is a warning, not a failure."""

    def fail(*args, **kwargs):
        """Raise as if the provenance file could not be written."""
        raise OSError("disk full")

    with mock.patch("playnano.io.provenance.write_provenance_sidecar", fail):
        with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
            export_gif(processed_stack, True, tmp_path, "movie", 50)
    assert (tmp_path / "movie_filtered.gif").is_file()
    assert "Could not write the provenance file" in caplog.text


def test_separate_runs_share_one_provenance_file(tmp_path, caplog):
    """Test that the same processing run twice adds to one file, not replaces it."""
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        for export_format in ("gif", "npz"):
            stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
            ProcessingPipeline(stack).add_filter("gaussian_filter", sigma=1.0).run()
            if export_format == "gif":
                export_gif(stack, True, tmp_path, "run", 50)
            else:
                export_bundles(stack, tmp_path, "run", ["npz"])
    outputs = _read_yaml(tmp_path / "run_filtered_provenance.yaml")["outputs"]
    assert [output["file"] for output in outputs] == [
        "run_filtered.gif",
        "run_filtered.npz",
    ]
    assert "Replacing" not in caplog.text


def test_nan_parameter_does_not_replace_file(tmp_path):
    """Test that a NaN parameter still lets two exports share one file."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    stack.provenance["processing"]["steps"][0]["params"]["level"] = float("nan")
    export_gif(stack, True, tmp_path, "run", 50)
    export_bundles(stack, tmp_path, "run", ["npz"])
    outputs = _read_yaml(tmp_path / "run_filtered_provenance.yaml")["outputs"]
    assert len(outputs) == 2


def test_other_channel_replaces_file(tmp_path, caplog):
    """Test that exports of another channel with the same name replace the file."""
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        for channel in ("height_trace", "height_retrace"):
            stack = load_afm_stack(SAMPLE_FILE, channel=channel)[:2]
            export_gif(stack, True, tmp_path, "raw", 50)
    provenance = _read_yaml(tmp_path / "raw_provenance.yaml")
    assert [output["file"] for output in provenance["outputs"]] == ["raw.gif"]
    assert provenance["channel"] == "height_retrace"
    assert "Replacing" in caplog.text


def test_slice_keeps_provenance_and_adds_a_step():
    """Test that a slice keeps acquisition and steps, and records select_frame_range."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    stack.acquisition["bidirectional"] = True
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    part = stack[1:3][1:]
    assert part.acquisition["bidirectional"] is True
    steps = part.provenance["processing"]["steps"]
    assert [step["name"] for step in steps] == [
        "remove_plane",
        "select_frame_range",
        "select_frame_range",
    ]
    assert [step["params"] for step in steps[1:]] == [
        {"start": 1, "end": 3},
        {"start": 1, "end": 2},
    ]
    assert "analysis" not in part.provenance


def test_slice_of_processed_stack_reruns_to_same_data(tmp_path):
    """Test that re-running a sliced processed stack's steps gives the same frames."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    ProcessingPipeline(stack).add_filter("remove_plane").add_filter(
        "drop_frames", indices_to_drop=[0]
    ).run()
    part = stack[0:2]
    export_gif(part, True, tmp_path, "part", 50)
    steps = parse_processing_file(str(tmp_path / "part_provenance.yaml"))
    assert steps[-1] == ("select_frame_range", {"start": 0, "end": 2})
    rerun = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    pipeline = ProcessingPipeline(rerun)
    for name, parameters in steps:
        pipeline.add_filter(name, **parameters)
    pipeline.run()
    np.testing.assert_array_equal(rerun.data, part.data)


def test_slicing_then_processing_keeps_the_slice_step(caplog):
    """Test that processing a slice keeps the slice step, without a warning."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[1:3]
    with caplog.at_level(logging.WARNING):
        ProcessingPipeline(stack).add_filter("remove_plane").run()
    warnings = [
        record for record in caplog.records if record.levelno >= logging.WARNING
    ]
    assert not warnings
    processing = stack.provenance["processing"]
    assert [step["name"] for step in processing["earlier_steps"]] == [
        "select_frame_range"
    ]
    assert [step["name"] for step in processing["steps"]] == ["remove_plane"]


def test_slice_with_a_step_is_a_custom_step(tmp_path):
    """Test that a slice with a step other than 1 is a custom step reproduce refuses."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[::2]
    export_gif(stack, True, tmp_path, "every_other", 50)
    path = tmp_path / "every_other_provenance.yaml"
    assert _read_yaml(path)["custom_steps_not_rerun"] == ["frame_slice"]
    with pytest.raises(ValueError, match="frame_slice"):
        actions.reproduce_mode(str(path))


def test_square_pixels_kept_by_slice(tmp_path):
    """Test that a slice of a resampled stack still re-runs with --square-pixels."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    stack.acquisition["resampled_to_square_pixels"] = True
    export_gif(stack[0:2], True, tmp_path, "part", 50)
    contents = read_provenance_file(tmp_path / "part_provenance.yaml")
    assert "--square-pixels" in rerun_commands(contents, "steps.yaml")[0]


def test_ome_tiff_input_steps_are_not_rerun(processed_stack, tmp_path):
    """Test that steps already in a loaded OME-TIFF file are listed, not re-run."""
    save_ome_tiff_stack(tmp_path / "done.ome.tif", processed_stack)
    reloaded = load_afm_stack(tmp_path / "done.ome.tif")
    ProcessingPipeline(reloaded).add_filter("zero_mean").run()
    export_gif(reloaded, True, tmp_path, "again", 50)
    provenance = _read_yaml(tmp_path / "again_filtered_provenance.yaml")
    assert provenance["already_applied"] == [
        FIRST_THREE_FRAMES,
        {"name": "remove_plane"},
    ]
    assert provenance["filters"] == [{"name": "zero_mean"}]
    notes = " ".join(rerun_notes(provenance))
    assert "already holds processed data" in notes


def test_h5_input_with_raw_layer_reruns_from_raw(processed_stack, tmp_path):
    """Test that an HDF5 file with its raw layer keeps its steps to re-run."""
    save_h5_bundle(tmp_path / "done.h5", processed_stack)
    reloaded = load_afm_stack(tmp_path / "done.h5")
    processing = reloaded.provenance["processing"]
    assert [step["name"] for step in processing["steps"]] == ["remove_plane"]
    # The fixture's slice was applied before the raw layer was taken.
    assert processing["steps_in_input_file"][0]["name"] == "select_frame_range"


def test_raw_export_steps_are_not_applied(processed_stack, tmp_path):
    """Test that a raw NPZ export's steps are set aside as not applied when loaded."""
    save_npz_bundle(tmp_path / "raw.npz", processed_stack, raw=True)
    processing = load_afm_stack(tmp_path / "raw.npz").provenance["processing"]
    assert processing["steps"] == []
    assert processing["steps_not_applied"][-1]["name"] == "remove_plane"


def test_rerun_settings_the_cli_cannot_set_are_noted(processed_stack, tmp_path):
    """Test that a scale bar turned off, z-range None and JPEG are handled."""
    export_image_sequence(
        processed_stack,
        True,
        tmp_path,
        "frames",
        50,
        fmt="jpg",
        zmin=None,
        zmax=None,
        draw_scale=False,
    )
    contents = read_provenance_file(
        tmp_path / "frames_filtered" / "frames_filtered_provenance.yaml"
    )
    (command,) = rerun_commands(contents, "steps.yaml")
    assert "--scale-bar-nm 0" in command and "--zmin" not in command
    notes = " ".join(rerun_notes(contents))
    assert "zmin was None" in notes and "JPEG" in notes


def test_rerun_of_processing_log_uses_its_channel(tmp_path):
    """Test that a processing log's command uses its channel and notes no exports."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_retrace")[:2]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    stack.export_processing_log(tmp_path / "log.json")
    contents = read_provenance_file(tmp_path / "log.json")
    (command,) = rerun_commands(contents, "steps.yaml")
    assert "--channel height_retrace" in command
    assert "exports nothing" in " ".join(rerun_notes(contents))


def test_rerun_commands_run_and_remake_data(tmp_path, monkeypatch):
    """Test that the printed process and analyze commands run and match the data."""
    monkeypatch.chdir(tmp_path)
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    analysis = AnalysisPipeline()
    analysis.add("count_nonzero")
    analysis.run(stack)
    export_gif(stack, True, tmp_path / "output", "run", 50)
    provenance_path = tmp_path / "output" / "run_filtered_provenance.yaml"
    contents = read_provenance_file(provenance_path)
    process_command, analyze_command = rerun_commands(contents, provenance_path)
    for command in (process_command, analyze_command):
        monkeypatch.setattr("sys.argv", shlex.split(command))
        entrypoint.main()  # exits on an error
    rerun = load_afm_stack(
        tmp_path / "reproduced" / "run_filtered.h5", channel="height_trace"
    )
    # HDF5 files store float32.
    np.testing.assert_array_equal(rerun.data, stack.data.astype(rerun.data.dtype))
    assert (tmp_path / "reproduced" / "run_filtered.gif").is_file()
    assert (tmp_path / "reproduced" / "run_analysis.h5").is_file()


def test_package_differences_skip_plugin_module_without_package():
    """Test that an importable plugin module with no package version is not reported."""
    contents = {"processing": {"packages": {"json": None}}}
    assert package_differences(contents) == []


def test_reproduce_warns_about_notes(processed_stack, tmp_path, caplog):
    """Test that playnano reproduce logs what the commands cannot re-make."""
    export_gif(processed_stack, True, tmp_path, "movie", 50, font_scale=3.0)
    with caplog.at_level(logging.WARNING, logger="playnano.cli.actions"):
        actions.reproduce_mode(str(tmp_path / "movie_filtered_provenance.yaml"))
    assert "font_scale" in caplog.text


def test_rerun_notes_different_settings(processed_stack, tmp_path):
    """Test that a GIF and video with different settings are noted."""
    export_gif(processed_stack, True, tmp_path, "movie", 50, cmap_name="viridis")
    export_video(processed_stack, True, tmp_path, "movie", 50, fmt="avi")
    contents = read_provenance_file(tmp_path / "movie_filtered_provenance.yaml")
    assert "different settings" in " ".join(rerun_notes(contents))


def test_reproduce_logs_missing_package(tmp_path, caplog):
    """Test that playnano reproduce logs a warning for a package not installed."""
    path = tmp_path / "x_provenance.yaml"
    path.write_text(
        "filters: []\ndetails:\n  processing:\n    steps: []\n"
        "    packages: {not_a_real_package: '1.0'}\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="playnano.cli.actions"):
        actions.reproduce_mode(str(path))
    assert 'pip install "not_a_real_package==1.0"' in caplog.text


def test_mask_cleared_by_video_step_is_not_a_step(tmp_path):
    """Test that the mask cleared after a video step adds no 'clear' to filters."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    (
        ProcessingPipeline(stack)
        .add_mask("mask_threshold", threshold=0.5)
        .add_filter("align_frames")
        .add_filter("remove_plane")
        .run()
    )
    export_gif(stack, True, tmp_path, "aligned", 50)
    path = tmp_path / "aligned_filtered_provenance.yaml"
    names = [step["name"] for step in _read_yaml(path)["filters"]]
    assert names == ["mask_threshold", "align_frames", "remove_plane"]
    rerun = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    pipeline = ProcessingPipeline(rerun)
    for name, parameters in parse_processing_file(str(path)):
        pipeline.add_filter(name, **parameters)
    pipeline.run()
    np.testing.assert_array_equal(rerun.data, stack.data)


def test_analyze_command_without_filtered_suffix(tmp_path):
    """Test that the analyze command finds the file when only masks were used."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    ProcessingPipeline(stack).add_mask("mask_threshold", threshold=0.5).run()
    analysis = AnalysisPipeline()
    analysis.add("count_nonzero")
    analysis.run(stack)
    export_gif(stack, True, tmp_path, "masked", 50)
    (provenance_path,) = tmp_path.glob("*_provenance.yaml")
    contents = read_provenance_file(provenance_path)
    _, analyze_command = rerun_commands(contents, "steps.yaml")
    output_name = provenance_path.name[: -len("_provenance.yaml")]
    assert f"reproduced/{output_name}.h5" in analyze_command


def test_rerun_command_keeps_dots_in_image_folder_name(processed_stack, tmp_path):
    """Test that an image folder name with dots is kept whole in the command."""
    name = "save-2023.06.29-13.36.53"
    export_image_sequence(processed_stack, True, tmp_path, name, 50)
    contents = read_provenance_file(
        tmp_path / f"{name}_filtered" / f"{name}_filtered_provenance.yaml"
    )
    assert rerun_commands(contents, "steps.yaml")[0].endswith(f"--output-name {name}")


def test_scale_bar_not_whole_number_is_rounded_and_noted(processed_stack, tmp_path):
    """Test that a scale bar of 12.5 nm becomes --scale-bar-nm 12 with a note."""
    export_gif(processed_stack, True, tmp_path, "movie", 12.5)
    contents = read_provenance_file(tmp_path / "movie_filtered_provenance.yaml")
    assert "--scale-bar-nm 12 " in rerun_commands(contents, "steps.yaml")[0]
    assert "whole numbers" in " ".join(rerun_notes(contents))


def test_loaded_file_of_processed_slice_does_not_rerun_slice(tmp_path):
    """Test that a saved, processed slice re-runs only steps added after loading."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[1:4]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    save_npz_bundle(tmp_path / "part.npz", stack)
    loaded = load_afm_stack(tmp_path / "part.npz")
    processing = loaded.provenance["processing"]
    assert [step["name"] for step in processing["steps_in_input_file"]] == [
        "select_frame_range"
    ]
    assert [step["name"] for step in processing["steps"]] == ["remove_plane"]
    export_gif(loaded, True, tmp_path, "again", 50)
    path = tmp_path / "again_filtered_provenance.yaml"
    assert _read_yaml(path)["filters"] == [{"name": "remove_plane"}]
    rerun = load_afm_stack(tmp_path / "part.npz")
    pipeline = ProcessingPipeline(rerun)
    for name, parameters in parse_processing_file(str(path)):
        pipeline.add_filter(name, **parameters)
    pipeline.run()
    # The file stores float32; processing its raw layer again differs only there.
    np.testing.assert_allclose(rerun.data, loaded.data, atol=1e-4)


def test_raw_export_of_slice_keeps_slice_as_applied(tmp_path):
    """Test that a raw export of a processed slice keeps the slice as applied."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[1:4]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    save_npz_bundle(tmp_path / "raw.npz", stack, raw=True)
    processing = load_afm_stack(tmp_path / "raw.npz").provenance["processing"]
    assert [step["name"] for step in processing["steps_in_input_file"]] == [
        "select_frame_range"
    ]
    assert [step["name"] for step in processing["steps_not_applied"]] == [
        "remove_plane"
    ]


def test_empty_slice_is_a_custom_step():
    """Test that an empty or reversed slice range is recorded as a custom step."""
    sliced = _slice_provenance({"processing": {"steps": []}}, (4, 2, 1))
    (step,) = sliced["processing"]["steps"]
    assert step["name"] == "frame_slice" and step["source"] == "custom"


def test_custom_slice_listed_after_processing():
    """Test that a frame_slice before processing stays in custom_steps."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[::2]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    names = [entry["name"] for entry in stack.provenance["processing"]["custom_steps"]]
    assert names == ["frame_slice"]


def test_input_hashed_once_for_several_exports(processed_stack, tmp_path):
    """Test that several exports of one stack read the input file once."""
    from playnano.io import provenance

    provenance._input_hash_cache.clear()
    with mock.patch.object(
        provenance, "file_sha256", wraps=provenance.file_sha256
    ) as hasher:
        export_bundles(processed_stack, tmp_path, "run", ["npz", "h5"])
        export_gif(processed_stack, True, tmp_path, "run", 50)
    hashed = [Path(call.args[0]).name for call in hasher.call_args_list]
    assert hashed.count(SAMPLE_FILE.name) == 1


def test_log_without_input_path_gets_placeholder():
    """Test that a record with no input path gives a placeholder and a note."""
    contents = {"processing": {"steps": [{"name": "remove_plane", "params": {}}]}}
    (command,) = rerun_commands(contents, "steps.yaml")
    assert "'<input file>'" in command and "--output-name output" in command
    assert "no input path" in " ".join(rerun_notes(contents))


def test_input_in_memory_folder_is_noted_for_rerun(tmp_path, monkeypatch):
    """Test that a stack made in memory with file_path='.' gets a note to check it."""
    monkeypatch.chdir(tmp_path)
    stack = AFMImageStack(
        np.random.default_rng(0).random((2, 8, 8)), 1.0, "height", Path(".")
    )
    export_gif(stack, True, tmp_path / "output", "memory", 0)
    provenance_path = tmp_path / "output" / "memory_provenance.yaml"
    notes = rerun_notes(read_provenance_file(provenance_path))
    assert any("not hashed" in note and "no AFM frame files" in note for note in notes)
    assert "not hashed" in provenance_path.read_text(encoding="utf-8")


def test_missing_input_is_noted_for_rerun(tmp_path):
    """Test that an input missing when exported gives a note naming its path."""
    missing = tmp_path / "not_there.jpk"
    contents = {
        "input": {"path": str(missing), "note": "input not found when exported"},
        "processing": {"steps": [{"name": "remove_plane", "params": {}}]},
    }
    (note,) = [note for note in rerun_notes(contents) if "not hashed" in note]
    assert str(missing) in note and "input not found" in note


def test_no_provenance_option_from_command_line(tmp_path, monkeypatch):
    """Test that playnano process --no-provenance writes no provenance file."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "playnano",
            "process",
            str(SAMPLE_FILE),
            "--make-gif",
            "--export",
            "npz",
            "--no-provenance",
            "--output-folder",
            str(tmp_path),
        ],
    )
    entrypoint.main()
    assert list(tmp_path.glob("*.gif"))
    assert not list(tmp_path.rglob("*_provenance.yaml"))


def test_other_frames_replace_file(tmp_path, caplog):
    """Test that exports of other frames with the same name replace the file."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        export_gif(stack[0:2], True, tmp_path, "part", 50)
        export_bundles(stack[1:3], tmp_path, "part", ["npz"])
    outputs = _read_yaml(tmp_path / "part_provenance.yaml")["outputs"]
    assert [output["file"] for output in outputs] == ["part.npz"]
    assert "Replacing" in caplog.text


def test_analyze_command_for_slice_of_processed_stack(tmp_path, monkeypatch):
    """Test that the analyze command finds the re-run file for a processed slice."""
    monkeypatch.chdir(tmp_path)
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    part = stack[0:2]
    analysis = AnalysisPipeline()
    analysis.add("count_nonzero")
    analysis.run(part)
    export_gif(part, True, tmp_path / "output", "part", 50)
    provenance_path = tmp_path / "output" / "part_provenance.yaml"
    commands = rerun_commands(read_provenance_file(provenance_path), provenance_path)
    for command in commands:
        monkeypatch.setattr("sys.argv", shlex.split(command))
        entrypoint.main()  # exits on an error
    assert (tmp_path / "reproduced" / "part_analysis.h5").is_file()


def test_image_sequence_lists_only_images_it_wrote(tmp_path, caplog):
    """Test that images left from an earlier, longer export are not listed."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    export_image_sequence(stack[0:4], True, tmp_path, "frames", 50)
    with caplog.at_level(logging.WARNING, logger="playnano.io.image_sequence_export"):
        export_image_sequence(stack[0:2], True, tmp_path, "frames", 50)
    folder = tmp_path / "frames"
    (output,) = _read_yaml(folder / "frames_provenance.yaml")["outputs"]
    assert output["data"]["n_frames"] == 2
    assert [entry["file"] for entry in output["files"]] == [
        "frames_0000.png",
        "frames_0001.png",
    ]
    assert output["files"][1]["sha256"] == _sha256(folder / "frames_0001.png")
    assert "2 images that this export did not write (frames_0002.png" in caplog.text


def test_other_software_versions_replace_file(tmp_path, caplog):
    """Test that an export made with another NumPy version replaces the file."""
    from playnano.utils.system_info import gather_environment_info

    def other_numpy():
        """Return the environment with another NumPy version."""
        return {**gather_environment_info(), "numpy_version": "0.0.1"}

    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    export_gif(stack, True, tmp_path, "run", 50)
    with (
        mock.patch("playnano.processing.pipeline.gather_environment_info", other_numpy),
        mock.patch("playnano.io.provenance.gather_environment_info", other_numpy),
        caplog.at_level(logging.WARNING, logger="playnano.io.provenance"),
    ):
        upgraded = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
        ProcessingPipeline(upgraded).add_filter("remove_plane").run()
        export_bundles(upgraded, tmp_path, "run", ["npz"])
    provenance = _read_yaml(tmp_path / "run_filtered_provenance.yaml")
    assert [output["file"] for output in provenance["outputs"]] == ["run_filtered.npz"]
    assert provenance["details"]["environment"]["numpy_version"] == "0.0.1"
    assert "software versions" in caplog.text


def test_other_input_file_replaces_file(tmp_path, caplog):
    """Test that an export of another input file with the same name replaces it."""
    copy = tmp_path / "copy.h5-jpk"
    copy.write_bytes(SAMPLE_FILE.read_bytes())
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        for input_file in (SAMPLE_FILE, copy):
            stack = load_afm_stack(input_file, channel="height_trace")[:2]
            export_gif(stack, True, tmp_path, "run", 50)
    provenance = _read_yaml(tmp_path / "run_provenance.yaml")
    assert len(provenance["outputs"]) == 1
    assert provenance["input"]["path"] == str(copy.resolve())
    assert "Replacing" in caplog.text


def test_other_analysis_replaces_file(processed_stack, tmp_path, caplog):
    """Test that an export after other analysis with the same name replaces it."""
    export_gif(processed_stack, True, tmp_path, "run", 50)
    analysis = AnalysisPipeline()
    analysis.add("count_nonzero")
    analysis.run(processed_stack)
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        export_bundles(processed_stack, tmp_path, "run", ["npz"])
    provenance = _read_yaml(tmp_path / "run_filtered_provenance.yaml")
    assert [output["file"] for output in provenance["outputs"]] == ["run_filtered.npz"]
    assert provenance["analysis"] == [{"name": "count_nonzero"}]
    assert "Replacing" in caplog.text


def test_raw_and_processed_exports_share_one_file(tmp_path):
    """Test that raw and processed exports of one stack, one name, share a file."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
    ProcessingPipeline(stack).add_mask("mask_threshold", threshold=0.5).run()
    export_gif(stack, True, tmp_path, "run", 50)
    export_bundles(stack, tmp_path, "run", ["npz"], raw=True)
    path = tmp_path / "run_provenance.yaml"
    outputs = _read_yaml(path)["outputs"]
    assert [(output["file"], output["data"]["raw"]) for output in outputs] == [
        ("run.gif", False),
        ("run.npz", True),
    ]
    contents = read_provenance_file(path)
    assert "Exports of raw data are not re-made" in " ".join(rerun_notes(contents))
    (command,) = rerun_commands(contents, "steps.yaml")
    assert "--export" not in command and "--make-gif" in command


def test_rerun_command_has_colour_and_z_range(processed_stack, tmp_path):
    """Test that the re-run command gives the colour map, z-range and frame rate."""
    export_video(
        processed_stack,
        True,
        tmp_path,
        "run",
        50,
        fmt="avi",
        fps=2.0,
        cmap_name="viridis",
        zmin=-1.5,
        zmax="auto",
    )
    contents = read_provenance_file(tmp_path / "run_filtered_provenance.yaml")
    (command,) = rerun_commands(contents, "steps.yaml")
    assert (
        "--make-video avi --cmap viridis --zmin=-1.5 --zmax auto --fps 2.0" in command
    )


def test_rerun_command_with_small_negative_zmin_runs(tmp_path, monkeypatch):
    """Test that a printed command with zmin -1e-05 is read by playnano process."""
    monkeypatch.chdir(tmp_path)
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    export_gif(stack, True, tmp_path / "output", "run", 50, zmin=-1e-05, zmax=3)
    provenance_path = tmp_path / "output" / "run_filtered_provenance.yaml"
    (command,) = rerun_commands(read_provenance_file(provenance_path), provenance_path)
    assert "--zmin=-1e-05 --zmax 3" in command
    monkeypatch.setattr("sys.argv", shlex.split(command))
    entrypoint.main()  # exits on an error
    assert (tmp_path / "reproduced" / "run_filtered.gif").is_file()


def test_reproduce_from_command_line_writes_workflow(
    processed_stack, tmp_path, monkeypatch, capsys
):
    """Test that playnano reproduce --workflow-file prints and writes the steps."""
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    workflow = tmp_path / "steps.yaml"
    monkeypatch.setattr(
        "sys.argv",
        [
            "playnano",
            "reproduce",
            str(tmp_path / "movie_filtered_provenance.yaml"),
            "--workflow-file",
            str(workflow),
        ],
    )
    entrypoint.main()
    printed = capsys.readouterr().out
    assert f"--processing-file {shlex.quote(str(workflow))}" in printed
    assert parse_processing_file(str(workflow))[-1] == ("remove_plane", {})


def test_slicing_leaves_the_stack_unchanged():
    """Test that slicing a stack does not change its data, frames or provenance."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    data = stack.data.copy()
    provenance = json.dumps(stack.provenance, sort_keys=True, default=str)
    part = stack[1:3]
    part.provenance["processing"]["steps"].append({"name": "changed"})
    np.testing.assert_array_equal(stack.data, data)
    assert len(stack.frame_metadata) == len(data)
    assert json.dumps(stack.provenance, sort_keys=True, default=str) == provenance


def _environment_with(**changes):
    """Return a function giving the current environment with some values changed."""
    from playnano.utils.system_info import gather_environment_info

    def changed_environment():
        """Return the environment with the changes applied."""
        return {**gather_environment_info(), **changes}

    return changed_environment


def _export_twice(tmp_path, processing_environment=None, export_environment=None):
    """Export a GIF, then an NPZ with the same name in the given environments."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    export_gif(stack, True, tmp_path, "run", 50)
    patches = []
    if processing_environment:
        patches.append(
            mock.patch(
                "playnano.processing.pipeline.gather_environment_info",
                processing_environment,
            )
        )
    if export_environment:
        patches.append(
            mock.patch(
                "playnano.io.provenance.gather_environment_info", export_environment
            )
        )
    for patch in patches:
        patch.start()
    try:
        again = load_afm_stack(SAMPLE_FILE, channel="height_trace")[:2]
        ProcessingPipeline(again).add_filter("remove_plane").run()
        export_bundles(again, tmp_path, "run", ["npz"])
    finally:
        for patch in patches:
            patch.stop()
    return _read_yaml(tmp_path / "run_filtered_provenance.yaml")


def test_other_platform_still_shares_file(tmp_path, caplog):
    """Test that an operating system update alone does not replace the file."""
    other_platform = _environment_with(platform="Linux-9.9.9-x86_64")
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        provenance = _export_twice(tmp_path, other_platform, other_platform)
    assert [output["file"] for output in provenance["outputs"]] == [
        "run_filtered.gif",
        "run_filtered.npz",
    ]
    assert provenance["details"]["environment"]["platform"] == "Linux-9.9.9-x86_64"
    assert "Replacing" not in caplog.text


def test_other_processing_environment_replaces_file(tmp_path, caplog):
    """Test that processing with another NumPy version alone replaces the file."""
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        provenance = _export_twice(
            tmp_path, processing_environment=_environment_with(numpy_version="0.0.1")
        )
    assert [output["file"] for output in provenance["outputs"]] == ["run_filtered.npz"]
    assert provenance["details"]["environment"]["numpy_version"] == "0.0.1"
    assert "software versions" in caplog.text


def test_other_export_environment_replaces_file(tmp_path, caplog):
    """Test that exporting with another NumPy version alone replaces the file."""
    with caplog.at_level(logging.WARNING, logger="playnano.io.provenance"):
        provenance = _export_twice(
            tmp_path, export_environment=_environment_with(numpy_version="0.0.1")
        )
    assert [output["file"] for output in provenance["outputs"]] == ["run_filtered.npz"]
    details = provenance["details"]
    assert details["export_environment"]["numpy_version"] == "0.0.1"
    assert details["environment"]["numpy_version"] != "0.0.1"
    assert "software versions" in caplog.text


def test_slicing_and_processing_twice_keeps_every_step():
    """Test that slice, process, slice, process keeps every earlier step in order."""
    stack = load_afm_stack(SAMPLE_FILE, channel="height_trace")[0:4]
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    part = stack[1:3]
    ProcessingPipeline(part).add_filter("zero_mean").run()
    processing = part.provenance["processing"]
    earlier = [
        (step["name"], step.get("params") or {}) for step in processing["earlier_steps"]
    ]
    assert earlier == [
        ("select_frame_range", {"start": 0, "end": 4}),
        ("remove_plane", {}),
        ("select_frame_range", {"start": 1, "end": 3}),
    ]
    assert [step["name"] for step in processing["steps"]] == ["zero_mean"]


def test_ome_tiff_saved_and_loaded_twice_keeps_applied_steps(processed_stack, tmp_path):
    """Test that steps_in_input_file survives saving and loading an OME-TIFF twice."""
    save_ome_tiff_stack(tmp_path / "first.ome.tif", processed_stack)
    first = load_afm_stack(tmp_path / "first.ome.tif")
    ProcessingPipeline(first).add_filter("zero_mean").run()
    save_ome_tiff_stack(tmp_path / "second.ome.tif", first)
    second = load_afm_stack(tmp_path / "second.ome.tif")
    processing = second.provenance["processing"]
    assert [step["name"] for step in processing["steps_in_input_file"]] == [
        "select_frame_range",
        "remove_plane",
        "zero_mean",
    ]
    assert processing["steps"] == []


def test_file_without_saved_data_is_taken_as_processed(processed_stack, tmp_path):
    """Test that a file saved before saved_data was recorded counts as processed."""
    save_npz_bundle(tmp_path / "new.npz", processed_stack, raw=True)
    with np.load(tmp_path / "new.npz", allow_pickle=False) as contents:
        arrays = {name: contents[name] for name in contents.files}
    provenance = json.loads(str(arrays["provenance_json"]))
    del provenance["saved_data"]
    arrays["provenance_json"] = np.array(json.dumps(provenance))
    np.savez(tmp_path / "old.npz", **arrays)
    old_processing = load_afm_stack(tmp_path / "old.npz").provenance["processing"]
    new_processing = load_afm_stack(tmp_path / "new.npz").provenance["processing"]
    assert "steps_not_applied" not in old_processing
    assert new_processing["steps_not_applied"][-1]["name"] == "remove_plane"
    kept = old_processing["steps"] + old_processing.get("steps_in_input_file", [])
    assert "remove_plane" in [step["name"] for step in kept]


def test_analysis_parameters_reach_provenance_and_workflow(processed_stack, tmp_path):
    """Test that an analysis step's parameters are in the file and workflow file."""
    analysis = AnalysisPipeline()
    analysis.add("log_blob_detection", min_sigma=2.0, threshold=0.05)
    analysis.run(processed_stack)
    export_gif(processed_stack, True, tmp_path, "movie", 50)
    path = tmp_path / "movie_filtered_provenance.yaml"
    assert _read_yaml(path)["analysis"] == [
        {"name": "log_blob_detection", "min_sigma": 2.0, "threshold": 0.05}
    ]
    workflow = write_workflow_file(read_provenance_file(path), tmp_path / "steps.yaml")
    assert parse_analysis_file(str(workflow)) == [
        ("log_blob_detection", {"min_sigma": 2.0, "threshold": 0.05})
    ]
