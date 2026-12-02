"""Tests for reading training logs and drawing the charts (training_log.py, charts.py)."""

import csv

import numpy as np
import pytest

from scripts.train import CSV_COLUMNS
from src.viz.charts import figure_pixels, save_training_figure, training_figure
from src.viz.training_log import moving_average, read_log

# What train.py wrote before it logged redundant and noisy actions
OLD_COLUMNS = ["episode", "total_steps", "steps", "reward", "goal_reached", "epsilon", "mean_loss"]


def write_log(path, n=30, actions=False):
    """A CSV shaped like the one scripts/train.py writes. With actions=False it has no redundant
    or noisy columns, like logs from before they existed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = CSV_COLUMNS if actions else OLD_COLUMNS
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        total = 0
        for episode in range(n):
            steps = max(6, 100 - 3 * episode)
            total += steps
            row = {
                "episode": episode,
                "total_steps": total,
                "steps": steps,
                "reward": 200 - steps,
                "train_reward": 200 - 2 * steps,
                "redundant": steps // 2,
                "noisy": steps // 5,
                "goal_reached": episode % 7 != 3,
                "epsilon": 0.5,
                "mean_loss": "",
            }
            writer.writerow([row[column] for column in columns])
    return path


def test_read_log(tmp_path):
    """Columns come back as arrays, and the run name is the folder's name. An old log has no
    redundant or noisy counts."""
    log = read_log(write_log(tmp_path / "tiny_seed0" / "episodes.csv"))
    assert len(log) == 30 and log.run_name == "tiny_seed0"
    assert log.steps[0] == 100 and log.reward[0] == 100.0
    assert log.total_steps[-1] == log.steps.sum()
    assert log.goal_reached.sum() == 26
    assert log.redundant is None and log.noisy is None


def test_read_log_with_action_counts(tmp_path):
    """A log with every column scripts/train.py writes also gives redundant and noisy counts."""
    log = read_log(write_log(tmp_path / "run" / "episodes.csv", actions=True))
    np.testing.assert_array_equal(log.redundant, log.steps // 2)
    np.testing.assert_array_equal(log.noisy, log.steps // 5)


@pytest.mark.parametrize(
    "actions, cut",
    [
        (True, "30,2000,6,194,188,"),  # empty redundant: int('') before the fix
        (True, "30,2000,6,194,188,3,1,Fal"),  # goal_reached cut short, later columns missing
        (False, "30,20"),  # an old log cut early: int(None) before the fix
    ],
)
def test_read_log_drops_a_last_row_cut_off_mid_write(tmp_path, actions, cut):
    """A run that is still training can end with a half-written row. That row is left out;
    complete rows stay, even with an empty mean_loss (write_log leaves it empty)."""
    path = write_log(tmp_path / "run" / "episodes.csv", actions=actions)
    with open(path, "a", encoding="utf-8") as f:
        f.write(cut)
    log = read_log(path)
    assert len(log) == 30 and log.episode[-1] == 29


def test_moving_average():
    """Each point averages up to `window` values ending at it."""
    np.testing.assert_allclose(moving_average([2, 4, 6, 8], 2), [2, 3, 5, 7])
    np.testing.assert_allclose(moving_average([1, 2, 3], 10), [1, 1.5, 2])
    assert len(moving_average([], 5)) == 0


def test_charts_render(tmp_path):
    """The figure draws to pixels of the requested size and saves as an image."""
    log = read_log(write_log(tmp_path / "run" / "episodes.csv"))
    pixels, (width, height) = figure_pixels(training_figure(log, size=(6, 4), dpi=50))
    assert (width, height) == (300, 200) and len(pixels) == width * height * 4
    out = tmp_path / "charts.png"
    save_training_figure(log, out)
    assert out.stat().st_size > 0


def test_charts_plot_against_training_steps(tmp_path):
    """Curves use the total_steps column for x, so short solved episodes don't stretch the axis."""
    log = read_log(write_log(tmp_path / "run" / "episodes.csv"))
    fig = training_figure(log, size=(6, 4), dpi=50)
    for ax in fig.get_axes():
        for line in ax.get_lines():
            np.testing.assert_array_equal(line.get_xdata(), log.total_steps)
    assert fig.get_axes()[-1].get_xlabel() == "Training steps"
