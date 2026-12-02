"""Tests for overlaying several runs' training curves (src/viz/compare.py, compare_runs.py)."""

import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.compare_runs import (
    config_runs,
    group_label,
    parse_run,
    select_groups,
    shared_algorithm,
)
from src.viz.compare import (
    comparison_figure,
    group_curve,
    group_runs,
    run_curve,
    save_comparison_figure,
    share_span,
)
from src.viz.training_log import read_log
from tests.test_viz_training_log import write_log


def make_logs(tmp_path, names, n=30, actions=False):
    """One fake training log per name, each in its own run folder."""
    return [
        read_log(write_log(tmp_path / name / "episodes.csv", n=n, actions=actions))
        for name in names
    ]


def log_from_rows(path, rows):
    """Write rows (dicts with the same keys) as an episodes.csv and read it back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return read_log(path)


def constant_log(path, reward, n=20, steps=10):
    """A log where every episode takes `steps` steps and scores `reward`."""
    rows = [
        {
            "episode": i,
            "total_steps": (i + 1) * steps,
            "steps": steps,
            "reward": reward,
            "goal_reached": True,
        }
        for i in range(n)
    ]
    return log_from_rows(path, rows)


def panels(fig):
    """The figure's axes in panel order: reward, steps, then redundant and noisy if drawn."""
    return list(fig.get_axes())


def legend_labels(fig):
    """The texts of the figure's one legend."""
    return [text.get_text() for text in fig.legends[0].get_texts()]


def test_group_runs_keeps_label_order(tmp_path):
    """Runs with the same label form one group; groups keep the order labels first appear in."""
    a0, a1, b0 = make_logs(tmp_path, ["a0", "a1", "b0"])
    groups = group_runs([("shaped", a0), ("sparse", b0), ("shaped", a1)])
    assert [g.label for g in groups] == ["shaped", "sparse"]
    assert groups[0].logs == (a0, a1) and groups[0].legend == "shaped (mean of 2)"
    assert groups[1].legend == "sparse"


def test_single_run_curve_is_its_moving_average(tmp_path):
    """One run is plotted at its own episode ends, with no band."""
    (log,) = make_logs(tmp_path, ["only"])
    steps, mean, low, high = group_curve((log,), "reward", window=5, span=100)
    np.testing.assert_array_equal(steps, log.total_steps)
    assert len(mean) == len(log)
    np.testing.assert_array_equal(low, mean)
    np.testing.assert_array_equal(high, mean)


def test_identical_runs_average_with_zero_spread(tmp_path):
    """Averaging copies of a run gives the same curve back and a zero-width band."""
    logs = make_logs(tmp_path, ["s0", "s1", "s2"])
    steps, mean, low, high = group_curve(tuple(logs), "steps", window=5, span=100)
    assert steps[0] == logs[0].total_steps[0] and steps[-1] == logs[0].total_steps[-1]
    np.testing.assert_allclose(high - low, 0, atol=1e-9)
    assert mean[0] == logs[0].steps[0]


def test_group_curve_covers_only_steps_every_run_reached(tmp_path):
    """A shorter run limits the shared axis to the steps both runs reached."""
    short = read_log(write_log(tmp_path / "short" / "episodes.csv", n=10))
    long_ = read_log(write_log(tmp_path / "long" / "episodes.csv", n=30))
    steps, _, _, _ = group_curve((short, long_), "reward", window=5, span=100)
    assert steps[-1] == short.total_steps[-1]


def test_band_is_clipped_to_the_lowest_and_highest_run(tmp_path):
    """4 seeds that solved the network (190) and 1 that hasn't (-700): mean + std is far above
    190, so the band stops at the best seed. mean - std is above -700, so it stays."""
    logs = [constant_log(tmp_path / f"s{i}" / "episodes.csv", 190) for i in range(4)]
    logs.append(constant_log(tmp_path / "s4" / "episodes.csv", -700))
    _, mean, low, high = group_curve(tuple(logs), "reward", window=5, span=100)
    std = np.std([190, 190, 190, 190, -700])
    assert (mean + std > 190).all()
    np.testing.assert_allclose(high, 190)
    np.testing.assert_allclose(low, mean - std)


def test_share_counts_the_actions_in_the_last_span_steps(tmp_path):
    """Redundant % is the redundant actions over all actions in the episodes that ended in the
    last `span` training steps, so a long episode counts for more than a short one."""
    rows = [
        {"episode": 0, "total_steps": 100, "steps": 100, "reward": 0, "redundant": 90},
        {"episode": 1, "total_steps": 110, "steps": 10, "reward": 0, "redundant": 0},
        {"episode": 2, "total_steps": 120, "steps": 10, "reward": 0, "redundant": 5},
    ]
    for row in rows:
        row.update(goal_reached=True, noisy=0)
    log = log_from_rows(tmp_path / "run" / "episodes.csv", rows)
    # Windows: episode 0 alone, then episodes 0-1 (ended after step 95), then 1-2 (after 105)
    np.testing.assert_allclose(
        run_curve(log, "redundant", window=20, span=15), [90, 100 * 90 / 110, 25]
    )


def test_share_span_is_4_percent_of_the_run():
    """2,000 steps for a run that ended at step 49,995; 20,000 for one near 500,000."""
    assert share_span(SimpleNamespace(total_steps=np.array([300, 49_995]))) == 2_000
    assert share_span(SimpleNamespace(total_steps=np.array([499_990]))) == 20_000


def alternating_log(path, n):
    """A log of 10-step episodes that alternate between 0 and 10 redundant actions."""
    rows = [
        {
            "episode": i,
            "total_steps": (i + 1) * 10,
            "steps": 10,
            "reward": 0,
            "goal_reached": True,
            "redundant": 10 * (i % 2),
            "noisy": 0,
        }
        for i in range(n)
    ]
    return log_from_rows(path, rows)


def test_each_run_uses_its_own_share_window(tmp_path):
    """A short run's redundant/noisy window is 4% of its own steps, not of the longest run's,
    which would smooth it over a large part of its length. The panel titles say so."""
    short = alternating_log(tmp_path / "short" / "episodes.csv", n=20)
    long_ = alternating_log(tmp_path / "long" / "episodes.csv", n=200)
    fig = comparison_figure([("short", short), ("long", long_)], size=(8, 5), dpi=50)
    redundant_ax = panels(fig)[2]
    # 4% of the short run's 200 steps is 8, less than an episode, so each point is one episode.
    # With the long run's window (80 steps) the points would average 8 episodes, about 50%.
    np.testing.assert_allclose(redundant_ax.get_lines()[0].get_ydata(), [0, 100] * 10)
    assert "in the last 4% of each run's steps" in redundant_ax.get_title(loc="left")


def test_runs_of_one_length_show_the_window_in_steps(tmp_path):
    """When every run has the same window, the titles give it in steps."""
    logs = [alternating_log(tmp_path / f"s{i}" / "episodes.csv", n=200) for i in range(2)]
    fig = comparison_figure([("a", logs[0]), ("b", logs[1])], size=(8, 5), dpi=50)
    assert "in the last 80 steps" in panels(fig)[3].get_title(loc="left")


def test_comparison_figure_has_two_panels_for_old_logs(tmp_path):
    """Logs without redundant/noisy columns give the reward and steps panels, one line per
    group, and the figure saves as an image."""
    a0, a1, b0 = make_logs(tmp_path, ["a0", "a1", "b0"])
    labeled = [("DQN", a0), ("DQN", a1), ("Double DQN", b0)]
    fig = comparison_figure(labeled, size=(6, 4), dpi=50)
    assert len(panels(fig)) == 2
    assert all(len(ax.get_lines()) == 2 for ax in panels(fig))
    # The groups have different numbers of runs, so the legend says how many
    assert legend_labels(fig) == ["DQN (mean of 2)", "Double DQN"]
    out = tmp_path / "comparison.png"
    save_comparison_figure(labeled, out)
    assert out.stat().st_size > 0


def test_comparison_figure_adds_redundant_and_noisy_panels(tmp_path):
    """Logs with redundant/noisy columns get four panels. When every group has the same number
    of runs, the legend is just the labels and the count goes in its title."""
    logs = make_logs(tmp_path, ["a0", "a1", "b0", "b1"], actions=True)
    labeled = [("sparse", logs[0]), ("sparse", logs[1]), ("shaped", logs[2]), ("shaped", logs[3])]
    fig = comparison_figure(labeled, title="tiny  ·  Double DQN", size=(8, 5), dpi=50)
    axes = panels(fig)
    assert len(axes) == 4
    assert all(len(ax.get_lines()) == 2 for ax in axes)
    assert "% of the actions in the last" in axes[2].get_title(loc="left")
    assert legend_labels(fig) == ["sparse", "shaped"]
    assert "mean of 2 runs per line" in fig.legends[0].get_title().get_text()
    assert fig.get_suptitle() == "tiny  ·  Double DQN"


def test_groups_without_action_counts_are_left_off_those_panels(tmp_path):
    """An old run is still drawn on the reward and steps panels, and the redundant and noisy
    panels say it wasn't logged."""
    (old,) = make_logs(tmp_path, ["old"])
    (new,) = make_logs(tmp_path, ["new"], actions=True)
    fig = comparison_figure([("old", old), ("new", new)], size=(8, 5), dpi=50)
    reward_ax, steps_ax, redundant_ax, noisy_ax = panels(fig)
    assert len(reward_ax.get_lines()) == len(steps_ax.get_lines()) == 2
    for ax in (redundant_ax, noisy_ax):
        assert len(ax.get_lines()) == 1
        assert ax.get_title(loc="left").endswith("not logged for old")


def test_runs_with_no_episodes_are_left_out(tmp_path):
    """A run that has just started has only the header row: it is left out with a warning,
    and the other runs are drawn as usual."""
    (full,) = make_logs(tmp_path, ["full"], actions=True)
    (empty,) = make_logs(tmp_path, ["empty"], n=0, actions=True)
    with pytest.warns(UserWarning, match="Leaving out empty"):
        fig = comparison_figure([("default", full), ("sparse", empty)], size=(8, 5), dpi=50)
    assert legend_labels(fig) == ["default"]
    assert all(len(ax.get_lines()) == 1 for ax in panels(fig))


def test_comparison_figure_needs_a_run_with_episodes(tmp_path):
    """With no episodes in any run there is nothing to draw."""
    (empty,) = make_logs(tmp_path, ["empty"], n=0)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="logged an episode"):
        comparison_figure([("default", empty)])


def test_share_panels_label_ticks_below_1_percent(tmp_path):
    """A share under 1% gets ticks like 0.1%, not a lone 0%."""
    log = constant_log(tmp_path / "run" / "episodes.csv", reward=100, steps=500)
    log = replace(log, redundant=np.full(len(log), 2), noisy=np.ones(len(log), dtype=int))
    fig = comparison_figure([("shaped", log)], size=(8, 5), dpi=50)
    fig.canvas.draw()
    assert "0.1%" in [label.get_text() for label in panels(fig)[3].get_yticklabels()]


def test_parse_run():
    """RUN=LABEL splits into both parts; a bare RUN has no label."""
    assert parse_run("tiny_seed0=sparse") == ("tiny_seed0", "sparse")
    assert parse_run("tiny_seed0") == ("tiny_seed0", None)


def test_config_runs_groups_by_algorithm(tmp_path):
    """Runs of one config are found and grouped by the part between config and seed; runs of
    configs that only share a prefix (tiny-small) and old names without a group are skipped."""
    for name in [
        "tiny_ddqn_seed10",
        "tiny_ddqn_seed2",
        "tiny_dqn_seed0",
        "tiny-small_ddqn_seed0",
        "tiny_seed0",
    ]:
        write_log(tmp_path / name / "episodes.csv", n=3)
    (tmp_path / "tiny_ddqn_seed5").mkdir()  # no episodes.csv yet: skipped
    found = config_runs("configs/tiny.yml", tmp_path)
    assert [(group, folder.name) for group, folder in found] == [
        ("ddqn", "tiny_ddqn_seed2"),
        ("ddqn", "tiny_ddqn_seed10"),
        ("dqn", "tiny_dqn_seed0"),
    ]
    assert not config_runs("small-linear", tmp_path)


def test_select_groups_keeps_named_groups_in_order():
    """--groups keeps only the groups it names, in its order, with each group's seeds in order.
    A group with no runs is an error that lists the groups there are."""
    found = [
        ("ddqn_default", Path("d0")),
        ("ddqn_default", Path("d1")),
        ("ddqn_shaped", Path("s0")),
        ("dqn_default", Path("old0")),
    ]
    assert select_groups(found, ["ddqn_shaped", "ddqn_default"]) == [
        ("ddqn_shaped", Path("s0")),
        ("ddqn_default", Path("d0")),
        ("ddqn_default", Path("d1")),
    ]
    with pytest.raises(ValueError, match="Groups found: ddqn_default, ddqn_shaped, dqn_default"):
        select_groups(found, ["ddqn_sparse"])


def test_group_labels():
    """<algorithm>_<reward> groups get readable labels, and the algorithm moves to the title
    when every group shares it. Other names are kept as they are."""
    assert group_label("ddqn_shaped") == "Double DQN, shaped"
    assert group_label("ddqn_shaped", with_algorithm=False) == "shaped"
    assert group_label("dqn_default") == "DQN, default"
    assert group_label("ddqn") == "ddqn"
    assert shared_algorithm(["ddqn_default", "ddqn_sparse"]) == "Double DQN"
    assert shared_algorithm(["ddqn_default", "dqn_default"]) is None
    assert shared_algorithm(["ddqn_default", "ddqn"]) is None
