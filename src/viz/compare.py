"""Overlay the training curves of several runs on one chart.

Generic on purpose: each run gets a label, and the chart doesn't care what the labels mean
(seeds, DQN vs Double DQN, sparse vs shaped reward). Runs that share a label are one group:
their curves are averaged and drawn with a band of one standard deviation across the runs.

Four panels: total reward and steps per episode, and the share of actions that were redundant
and that were noisy. Logs written before the redundant and noisy columns existed are left off
those two panels, and when no run has them the chart only has the first two.

Like charts.py, the x-axis is training steps, so runs of different lengths line up.
"""

from dataclasses import dataclass
from itertools import cycle

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.viz.charts import BACKGROUND, MUTED, STEPS_LABEL, TEXT, style_axes
from src.viz.training_log import moving_average

GROUP_COLORS = ["#ffb547", "#4cc9f0", "#b388ff", "#06d6a0", "#ff5c7a", "#f4a3d7", "#9be564"]
GRID_POINTS = 400  # points on the shared step axis that a group's runs are averaged on
SHARE_SPAN = 0.04  # the redundant/noisy window, as a share of the longest run's training steps

# (episodes.csv column, panel title). The reward column is PenGym's reward whatever reward the
# agent trained on (see scripts/train.py), so every group is measured on the same scale.
PANELS = (
    ("reward", "Total reward per episode (PenGym's reward)"),
    ("steps", "Steps per episode"),
    ("redundant", "Redundant actions (% of the actions in the last {span:,} steps)"),
    ("noisy", "Noisy actions (% of the actions in the last {span:,} steps)"),
)
SHARE_COLUMNS = ("redundant", "noisy")


@dataclass(frozen=True)
class RunGroup:
    """Runs that share a label."""

    label: str
    logs: tuple

    @property
    def legend(self):
        """The label, plus how many runs were averaged when there is more than one."""
        return self.label if len(self.logs) == 1 else f"{self.label} (mean of {len(self.logs)})"

    def has(self, column):
        """Whether every run in the group logged this column."""
        return all(getattr(log, column) is not None for log in self.logs)


def group_runs(labeled_logs):
    """Group (label, TrainingLog) pairs by label, in the order labels first appear."""
    groups = {}
    for label, log in labeled_logs:
        groups.setdefault(label, []).append(log)
    return [RunGroup(label, tuple(logs)) for label, logs in groups.items()]


def share_span(logs):
    """The redundant/noisy window in training steps: SHARE_SPAN of the longest run (so of the
    chart's width), rounded to 2 significant digits. 2,000 steps for a 50,000-step run."""
    longest = max(log.total_steps[-1] for log in logs)
    return max(1, int(float(f"{SHARE_SPAN * longest:.2g}")))


def run_curve(log, column, window, span):
    """One run's curve for an episodes.csv column, one point per episode.

    Reward and steps: the moving average over the last `window` episodes. Redundant and noisy:
    the % of the actions in the episodes that ended in the last `span` training steps that were
    redundant (or noisy), i.e. their total over the total steps, like the training ratios in
    scripts/evaluate.py. A window of steps keeps these smooth once episodes get short: 20 solved
    episodes of 7 steps are only 140 actions, so a single wasted action moves the line.
    """
    if column not in SHARE_COLUMNS:
        return moving_average(getattr(log, column), window)
    counts = np.cumsum(np.insert(getattr(log, column), 0, 0))
    steps = np.cumsum(np.insert(log.steps, 0, 0))
    # Episode i's window runs from the first episode that ended within `span` steps of it to i
    first = np.searchsorted(log.total_steps, log.total_steps - span, side="right")
    last = np.arange(1, len(log) + 1)
    return 100 * (counts[last] - counts[first]) / (steps[last] - steps[first])


def group_curve(logs, column, window, span):
    """A group's curve for one episodes.csv column, against training steps.

    Returns (steps, mean, low, high), where low and high bound the band. A single run is
    returned as is, with no band (low = high = mean). Several runs end episodes at different
    steps, so each run's curve is interpolated onto a shared grid that covers only the steps
    every run reached, then averaged.

    The band is one standard deviation either side of the mean, clipped to the lowest and
    highest run. Without the clip, 4 seeds that solved a network and 1 that hasn't yet give a
    band reaching far above the best reward any seed got.
    """
    curves = [(log.total_steps, run_curve(log, column, window, span)) for log in logs]
    if len(curves) == 1:
        steps, curve = curves[0]
        return steps, curve, curve, curve
    start = max(steps[0] for steps, _ in curves)
    end = min(steps[-1] for steps, _ in curves)
    grid = np.linspace(start, end, GRID_POINTS)
    stacked = np.array([np.interp(grid, steps, curve) for steps, curve in curves])
    mean, std = stacked.mean(axis=0), stacked.std(axis=0)
    low = np.maximum(mean - std, stacked.min(axis=0))
    high = np.minimum(mean + std, stacked.max(axis=0))
    return grid, mean, low, high


def comparison_figure(labeled_logs, title="", size=None, dpi=100, window=20):
    """Figure overlaying each group of runs on every panel, with one legend for all panels.

    Args:
        labeled_logs: (label, TrainingLog) pairs. Pairs with the same label are averaged.
        title: the figure's title, e.g. the scenario. The legend says what the curves and
            bands are.
        size: (width, height) in inches. Defaults to 12 x 7.5 with four panels, 9 x 6 with two.
        window: episodes in the reward and steps moving averages.
    """
    groups = group_runs(labeled_logs)
    with_actions = any(group.has(column) for group in groups for column in SHARE_COLUMNS)
    panels = PANELS if with_actions else PANELS[:2]
    columns = 2 if with_actions else 1
    span = share_span([log for _, log in labeled_logs])
    fig = Figure(
        figsize=size or ((12.0, 7.5) if with_actions else (9.0, 6.0)),
        dpi=dpi,
        facecolor=BACKGROUND,
        layout="constrained",
    )
    axes = fig.subplots(2, columns, sharex=True).flatten()
    # The legend counts runs only when groups have different numbers of them; otherwise the
    # count goes in the legend's title once
    same_size = len({len(group.logs) for group in groups}) == 1

    for ax, (column, panel_title) in zip(axes, panels):
        panel_title = panel_title.format(span=span)
        missing = [group.label for group in groups if not group.has(column)]
        if missing:
            panel_title += f"\nnot logged for {', '.join(missing)}"
        style_axes(ax, panel_title)
        for color, group in zip(cycle(GROUP_COLORS), groups):
            if not group.has(column):
                continue
            steps, mean, low, high = group_curve(group.logs, column, window, span)
            label = group.label if same_size else group.legend
            ax.plot(steps, mean, color=color, linewidth=2.0, label=label)
            if len(group.logs) > 1:
                ax.fill_between(steps, low, high, color=color, alpha=0.18, lw=0)
        if column in SHARE_COLUMNS:
            ax.set_ylim(bottom=0)
            # Whole-number ticks, so "0 decimals" never rounds a 2.5% tick to "2%"
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))

    for ax in axes[-columns:]:
        ax.set_xlabel(STEPS_LABEL, color=MUTED)
    # The reward panel has every group: its lines make the legend
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=len(labels),
        fontsize=9,
        frameon=False,
        labelcolor=TEXT,
        title=describe_curves(groups, window, with_actions),
        title_fontsize=8,
    )
    legend.get_title().set_color(MUTED)
    if title:
        fig.suptitle(title, color=TEXT, fontsize=12)
    return fig


def describe_curves(groups, window, with_actions):
    """The legend's title: what each curve and band shows."""
    sizes = {len(group.logs) for group in groups}
    averaged = max(sizes, default=1) > 1
    average = f"{window}-episode moving average"
    parts = [f"reward and steps: {average}" if with_actions else average]
    if averaged and len(sizes) == 1:
        parts.insert(0, f"mean of {max(sizes)} runs per line")
    if averaged:
        parts.append("band = ±1 std across runs, clipped to the lowest and highest run")
    return "  ·  ".join(parts)


def save_comparison_figure(labeled_logs, path, title="", window=20):
    """Save the comparison chart as an image file (format from the extension)."""
    fig = comparison_figure(labeled_logs, title=title, window=window)
    fig.savefig(path, facecolor=fig.get_facecolor())
