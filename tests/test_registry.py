"""Tests for the processing step registry."""

import logging

import numpy as np
import pytest

import playnano
from playnano import afm_stack
from playnano.afm_stack import AFMImageStack
from playnano.processing import registry
from playnano.processing.pipeline import ProcessingPipeline


def _small_stack():
    """Return a two-frame stack of ones."""
    return AFMImageStack(
        data=np.ones((2, 4, 4)),
        pixel_size_nm=1.0,
        channel="height",
        file_path="dummy",
        frame_metadata=[{"timestamp": 0.0}, {"timestamp": 1.0}],
    )


def add_one(frame):
    """Return the frame plus one (a fake plugin filter)."""
    return frame + 1.0


def double_all(stack_array):
    """Return the stack times two (a fake video processing plugin)."""
    return stack_array * 2.0


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("clear", "clear"),
        ("mask_threshold", "mask"),
        ("remove_plane", "filter"),
        ("align_frames", "video_processing"),
        ("drop_frames", "stack_edit"),
    ],
)
def test_resolve_step_builtin_kinds(name, kind):
    """Test that built-in steps resolve to their kind with playnano as source."""
    found_kind, function, source = registry.resolve_step(name)
    assert found_kind == kind
    assert (function is None) == (name == "clear")
    assert source.name == "playnano"
    assert source.version == playnano.__version__


def test_resolve_step_plugin(fake_plugins, fake_entry_point):
    """Test that a filter plugin resolves as a filter from its package."""
    fake_plugins({"playnano.filters": [fake_entry_point("plugin_filter", add_one)]})
    kind, function, source = registry.resolve_step("plugin_filter")
    assert kind == "filter"
    assert function is add_one
    assert source == registry.StepSource("fakepkg", "1.2.3")


def test_resolve_step_video_plugin(fake_plugins, fake_entry_point):
    """Test that a video plugin resolves as video processing from its package."""
    entry_point = fake_entry_point("plugin_video", double_all, "videopkg", "0.3")
    fake_plugins({"playnano.video_processing": [entry_point]})
    kind, function, source = registry.resolve_step("plugin_video")
    assert kind == "video_processing"
    assert function is double_all
    assert (source.name, source.version) == ("videopkg", "0.3")


def test_resolve_step_video_filter(monkeypatch):
    """Test that video processing steps are found in VIDEO_FILTER_MAP."""
    monkeypatch.setitem(registry.VIDEO_FILTER_MAP, "fake_video_filter", double_all)
    kind, function, _ = registry.resolve_step("fake_video_filter")
    assert kind == "video_processing"
    assert function is double_all


def test_resolve_step_stack_edit(monkeypatch):
    """Test that stack edit steps are found in STACK_EDIT_MAP."""

    def fake_edit(stack_array, **kwargs):
        return stack_array

    monkeypatch.setitem(registry.STACK_EDIT_MAP, "fake_edit", fake_edit)
    kind, function, _ = registry.resolve_step("fake_edit")
    assert kind == "stack_edit"
    assert function is fake_edit


def test_resolve_step_custom_uses_given_dict():
    """Test that custom steps are found in the given dict with source custom."""
    kind, function, source = registry.resolve_step(
        "my_step", {"my_step": ("filter", add_one)}
    )
    assert (kind, function, source.name, source.version) == (
        "filter",
        add_one,
        "custom",
        None,
    )


def test_resolve_step_unknown_lists_step_names():
    """Test that an unknown name raises ValueError listing the step names."""
    with pytest.raises(ValueError, match="Unrecognized step 'not_a_step'") as error:
        registry.resolve_step("not_a_step")
    assert "remove_plane" in str(error.value) and "clear" in str(error.value)


def test_step_names_sorted_and_includes_plugins(fake_plugins, fake_entry_point):
    """Test that step_names is sorted and lists built-in steps and plugins."""
    fake_plugins({"playnano.filters": [fake_entry_point("plugin_filter", add_one)]})
    names = registry.step_names()
    assert names == sorted(names)
    assert {"clear", "remove_plane", "drop_frames", "plugin_filter"} <= set(names)
    assert not any(name.startswith("_") for name in names)


def test_plugin_clashing_with_builtin_raises(fake_plugins, fake_entry_point):
    """Test that a plugin named like a built-in step raises naming both packages."""
    fake_plugins({"playnano.filters": [fake_entry_point("remove_plane", add_one)]})
    with pytest.raises(ValueError, match="'remove_plane'.*'fakepkg'"):
        registry.resolve_step("remove_plane")


def test_plugin_clash_warns_and_other_steps_work(
    fake_plugins, fake_entry_point, caplog
):
    """Test that a clashing plugin warns once and leaves other steps usable."""
    fake_plugins({"playnano.filters": [fake_entry_point("remove_plane", add_one)]})
    with caplog.at_level("WARNING", logger="playnano.processing.registry"):
        plugins = registry.load_plugins()
    assert "remove_plane" not in plugins
    assert "'fakepkg'" in caplog.text
    assert registry.resolve_step("drop_frames")[0] == "stack_edit"
    assert registry.resolve_step("zero_mean")[0] == "filter"


def test_two_plugins_with_one_name_raise(fake_plugins, fake_entry_point):
    """Test that two packages adding the same step name raise naming both."""
    fake_plugins(
        {
            "playnano.filters": [fake_entry_point("same", add_one, "first")],
            "playnano.video_processing": [
                fake_entry_point("same", double_all, "second")
            ],
        }
    )
    assert "same" not in registry.load_plugins()
    with pytest.raises(ValueError, match="'first' and 'second'"):
        registry.resolve_step("same")


def test_clash_with_builtin_names_only_the_plugin_package(
    fake_plugins, fake_entry_point
):
    """Test that a built-in clash message names the plugin package, not playnano."""
    fake_plugins({"playnano.filters": [fake_entry_point("remove_plane", add_one)]})
    message = registry.clash_message("remove_plane")
    assert "but 'fakepkg' adds a step" in message
    assert "'playnano'" not in message


def test_clash_within_one_package_names_it_once(fake_plugins, fake_entry_point):
    """Test that one package adding a name in both groups is named once."""
    fake_plugins(
        {
            "playnano.filters": [fake_entry_point("same", add_one)],
            "playnano.video_processing": [fake_entry_point("same", double_all)],
        }
    )
    message = registry.clash_message("same")
    assert "The package 'fakepkg' adds more than one step called 'same'" in message
    assert message.count("'fakepkg'") == 1


def test_clash_between_three_packages_lists_them(fake_plugins, fake_entry_point):
    """Test that three clashing packages are listed as 'a', 'b' and 'c'."""
    fake_plugins(
        {
            "playnano.filters": [
                fake_entry_point("same", add_one, "first"),
                fake_entry_point("same", add_one, "second"),
            ],
            "playnano.video_processing": [
                fake_entry_point("same", double_all, "third")
            ],
        }
    )
    assert "'first', 'second' and 'third' each add" in registry.clash_message("same")


def test_clashing_names_are_not_steps(fake_plugins, fake_entry_point):
    """Test that is_step and step_names leave out names that clash."""
    fake_plugins(
        {
            "playnano.filters": [
                fake_entry_point("remove_plane", add_one),
                fake_entry_point("same", add_one, "first"),
                fake_entry_point("same", add_one, "second"),
            ]
        }
    )
    assert not registry.is_step("remove_plane")
    assert not registry.is_step("same")
    assert {"remove_plane", "same"}.isdisjoint(registry.step_names())
    assert registry.clash_message("zero_mean") is None


def test_custom_step_cannot_take_a_clashing_name(fake_plugins, fake_entry_point):
    """Test that a custom step cannot use a name that two packages add."""
    fake_plugins(
        {
            "playnano.filters": [
                fake_entry_point("same", add_one, "first"),
                fake_entry_point("same", add_one, "second"),
            ]
        }
    )
    with pytest.raises(ValueError, match="already a playNano step"):
        ProcessingPipeline(_small_stack()).add_filter("same", fn=add_one)


def test_plugins_are_read_once(fake_plugins, monkeypatch):
    """Test that load_plugins reads the entry points once until its cache clears."""
    calls = []
    fake_plugins({})
    monkeypatch.setattr(
        registry.metadata,
        "entry_points",
        lambda group=None: calls.append(group) or [],
    )
    registry.load_plugins.cache_clear()
    registry.load_plugins()
    registry.load_plugins()
    assert calls == list(registry.PLUGIN_GROUPS)


def test_plugin_that_cannot_load_names_package(fake_plugins, fake_entry_point):
    """Test that a plugin failing to import names its package and says reinstall."""
    broken = fake_entry_point("broken", ModuleNotFoundError("no module x"))
    fake_plugins({"playnano.filters": [broken]})
    with pytest.raises(ImportError, match="'fakepkg'.*reinstall") as error:
        registry.resolve_step("broken")
    assert isinstance(error.value.__cause__, ModuleNotFoundError)


def test_plugin_without_distribution_is_named_by_module(fake_plugins, fake_entry_point):
    """Test that an entry point with no package is named after its top-level module."""
    entry_point = fake_entry_point("orphan", add_one, package=None)
    fake_plugins({"playnano.filters": [entry_point]})
    source = registry.resolve_step("orphan")[2]
    assert source == registry.StepSource("loose_module", None)


def test_editable_plugin_is_marked(fake_plugins, fake_entry_point):
    """Test that a plugin installed in editable mode has editable set."""
    entry_point = fake_entry_point("dev_step", add_one, editable=True)
    fake_plugins({"playnano.filters": [entry_point]})
    source = registry.resolve_step("dev_step")[2]
    assert source.editable
    assert source.as_record()["source_editable"] is True


def test_is_step_matches_resolve_step(fake_plugins, fake_entry_point):
    """Test that is_step is True for built-in steps and plugins only."""
    fake_plugins({"playnano.filters": [fake_entry_point("plugin_filter", add_one)]})
    assert registry.is_step("clear") and registry.is_step("plugin_filter")
    assert not registry.is_step("get_frame")


def test_old_imports_still_work():
    """Test that the tables can still be imported from playnano.afm_stack."""
    assert afm_stack.FILTER_MAP is registry.FILTER_MAP
    assert afm_stack.MASK_FILTERS_MAP is registry.MASK_FILTERS_MAP


def test_stack_resolve_step_wraps_registry():
    """Test that AFMImageStack._resolve_step returns the registry's kind and fn."""
    kind, function = _small_stack()._resolve_step("remove_plane")
    assert (kind, function) == ("filter", registry.FILTER_MAP["remove_plane"])


def test_step_records_have_source_fields(fake_plugins, fake_entry_point):
    """Test that each step record has source and source_version."""
    entry_point = fake_entry_point("plugin_filter", add_one, "fakepkg", "1.2.3")
    fake_plugins({"playnano.filters": [entry_point]})
    stack = _small_stack()
    (
        ProcessingPipeline(stack)
        .add_filter("remove_plane")
        .add_filter("plugin_filter")
        .add_filter("my_step", fn=add_one)
        .run()
    )
    records = stack.provenance["processing"]["steps"]
    sources = [(record["source"], record["source_version"]) for record in records]
    assert sources == [
        ("playnano", playnano.__version__),
        ("fakepkg", "1.2.3"),
        ("custom", None),
    ]
    assert [record["step_type"] for record in records] == ["filter"] * 3
    assert records[1]["version"] is None
    np.testing.assert_allclose(stack.data[:, 0, 0], 2.0)


def test_packages_lists_every_package_that_supplied_a_step(
    fake_plugins, fake_entry_point
):
    """Test that provenance packages lists playnano and plugin versions only."""
    fake_plugins(
        {
            "playnano.filters": [fake_entry_point("plugin_filter", add_one)],
            "playnano.video_processing": [
                fake_entry_point("plugin_video", double_all, "videopkg", "0.3")
            ],
        }
    )
    stack = _small_stack()
    (
        ProcessingPipeline(stack)
        .add_filter("plugin_filter")
        .add_filter("plugin_video")
        .add_filter("remove_plane")
        .add_filter("my_step", fn=add_one)
        .run()
    )
    processing = stack.provenance["processing"]
    assert processing["packages"] == {
        "fakepkg": "1.2.3",
        "videopkg": "0.3",
        "playnano": playnano.__version__,
    }
    assert [step["name"] for step in processing["custom_steps"]] == ["my_step"]
    assert processing["steps"][1]["step_type"] == "video_processing"


def test_packages_lists_playnano_when_every_step_is_a_plugin(
    fake_plugins, fake_entry_point
):
    """Test that provenance packages lists playnano even with only plugin steps."""
    fake_plugins({"playnano.filters": [fake_entry_point("plugin_filter", add_one)]})
    stack = _small_stack()
    ProcessingPipeline(stack).add_filter("plugin_filter").run()
    assert stack.provenance["processing"]["packages"] == {
        "playnano": playnano.__version__,
        "fakepkg": "1.2.3",
    }


def test_editable_package_warns_once_per_run(fake_plugins, caplog, fake_entry_point):
    """Test that steps from an editable package warn once per run."""
    entry_point = fake_entry_point("dev_step", add_one, "devpkg", editable=True)
    fake_plugins({"playnano.filters": [entry_point]})
    stack = _small_stack()
    pipeline = ProcessingPipeline(stack).add_filter("dev_step").add_filter("dev_step")
    with caplog.at_level(logging.WARNING, logger="playnano.processing.pipeline"):
        pipeline.run()
    warnings = [
        record.message for record in caplog.records if "editable" in record.message
    ]
    assert len(warnings) == 1 and "devpkg 1.2.3" in warnings[0]
    assert stack.provenance["processing"]["steps"][0]["source_editable"] is True


def test_custom_step_named_like_plugin_raises(fake_plugins, fake_entry_point):
    """Test that a custom step cannot take the name of an installed plugin."""
    fake_plugins({"playnano.filters": [fake_entry_point("plugin_filter", add_one)]})
    with pytest.raises(ValueError, match="already a playNano step"):
        ProcessingPipeline(_small_stack()).add_filter("plugin_filter", fn=add_one)


def test_builtin_steps_are_never_marked_editable(caplog):
    """Test that playNano's own steps record no source_editable and do not warn."""
    assert not registry.playnano_source().editable
    stack = _small_stack()
    with caplog.at_level(logging.WARNING, logger="playnano.processing.pipeline"):
        ProcessingPipeline(stack).add_filter("remove_plane").run()
    assert "source_editable" not in stack.provenance["processing"]["steps"][0]
    assert "editable" not in caplog.text
