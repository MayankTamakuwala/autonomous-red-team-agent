"""Reads the per-episode CSV that scripts/train.py writes (results/<run_name>/episodes.csv)."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The columns read_log converts to numbers or booleans
READ_COLUMNS = ("episode", "total_steps", "steps", "reward", "goal_reached", "redundant", "noisy")


@dataclass(frozen=True)
class TrainingLog:  # pylint: disable=too-many-instance-attributes
    """One training run's per-episode columns, as NumPy arrays."""

    path: Path
    episode: np.ndarray
    total_steps: np.ndarray  # environment steps taken in training when the episode ended
    steps: np.ndarray
    reward: np.ndarray
    goal_reached: np.ndarray
    # Redundant and noisy actions per episode. None for logs written before these columns existed.
    redundant: np.ndarray | None = None
    noisy: np.ndarray | None = None

    @property
    def run_name(self):
        """The run's folder name, e.g. "tiny_seed0"."""
        return self.path.parent.name

    def __len__(self):
        return len(self.episode)


def read_log(path):
    """Read an episodes.csv file. Columns the charts don't use are ignored."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []
    # train.py writes the file in chunks, so a run that is still training can end mid-row
    if rows and is_cut_off(rows[-1]):
        rows.pop()

    def ints(column):
        return np.array([int(r[column]) for r in rows], dtype=int)

    def optional_ints(column):
        return ints(column) if column in columns else None

    return TrainingLog(
        path=path,
        episode=ints("episode"),
        total_steps=ints("total_steps"),
        steps=ints("steps"),
        reward=np.array([float(r["reward"]) for r in rows], dtype=float),
        goal_reached=np.array([r["goal_reached"] == "True" for r in rows], dtype=bool),
        redundant=optional_ints("redundant"),
        noisy=optional_ints("noisy"),
    )


def is_cut_off(row):
    """Whether a row was cut off while being written: it has fewer values than the header
    (csv fills the missing ones with None), or a column read_log converts is empty. An empty
    value alone isn't enough: mean_loss is empty in complete rows until learning starts."""
    return None in row.values() or any(row.get(column) == "" for column in READ_COLUMNS)


def moving_average(values, window):
    """Mean of each value and up to window - 1 values before it.

    The first few points average over fewer values, so the curve starts at the first episode.
    """
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    sums = np.cumsum(np.insert(values, 0, 0.0))
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - window)
    return (sums[ends] - sums[starts]) / (ends - starts)
