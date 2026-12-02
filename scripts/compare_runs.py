"""Overlay the training curves of several runs on one chart and save it as an image.

Usage:
    python scripts/compare_runs.py --config tiny --groups ddqn_default ddqn_sparse ddqn_shaped
    python scripts/compare_runs.py --config tiny    # every tiny run, grouped by algorithm + reward
    python scripts/compare_runs.py tiny_ddqn_default_seed0 tiny_ddqn_default_seed1
    python scripts/compare_runs.py tiny_ddqn_sparse_seed0=sparse tiny_ddqn_shaped_seed0=shaped

--config NAME finds every run in results/ named <NAME>_<group>_seed<N>, the way
scripts/train.py names runs, and averages each group's seeds into one curve. The group is
whatever sits between the config name and the seed (ddqn_default, ddqn_shaped, ...), so "tiny"
matches tiny_ddqn_default_seed0 but not tiny-small_ddqn_default_seed0. NAME can also be a
config path like configs/tiny.yml. --groups keeps only the groups it names, in that order.

Groups named <algorithm>_<reward> are labeled "Double DQN, shaped". When every group uses the
same algorithm, the label is just the reward ("shaped") and the algorithm goes in the title.

Each RUN argument is RUN or RUN=LABEL. RUN is a folder name in results/, or a path to a run
folder or to its episodes.csv. Without a label, the run's name is used. Runs that share a label
are averaged into one curve, with a band of one standard deviation across them. To add a run
to a --config group, give it the group's label as the legend shows it, e.g.
my_run="Double DQN, default" (my_run=ddqn_default makes a separate group).
"""

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
# Lets `python scripts/compare_runs.py` import from src/ (the repo root is not on the path)
sys.path.insert(0, str(REPO_ROOT))

# pylint: disable=wrong-import-position
from src.viz.compare import drop_empty_runs, save_comparison_figure
from src.viz.training_log import read_log

# pylint: enable=wrong-import-position

ALGORITHM_NAMES = {"dqn": "DQN", "ddqn": "Double DQN"}


def parse_run(arg):
    """Split "RUN=LABEL" into (RUN, LABEL). Without "=LABEL", the label is None."""
    run, _, label = arg.partition("=")
    return run, label or None


def episodes_csv(run):
    """The episodes.csv for a run name, run folder, or CSV path. Exits if it doesn't exist."""
    path = Path(run)
    if not path.exists():
        path = RESULTS_DIR / run
    if path.is_dir():
        path = path / "episodes.csv"
    if not path.is_file():
        runs = sorted(p.parent.name for p in RESULTS_DIR.glob("*/episodes.csv"))
        sys.exit(f"No episodes.csv for '{run}'. Runs in results/: {', '.join(runs) or 'none'}")
    return path


def config_runs(config, results_dir=RESULTS_DIR):
    """Every run of one config in results_dir, as (group, run folder) pairs.

    Matches folders named <config>_<group>_seed<N> that hold an episodes.csv, sorted by group
    and then seed number.
    """
    name = Path(config).stem
    pattern = re.compile(rf"{re.escape(name)}_(?P<group>.+)_seed(?P<seed>\d+)")
    found = []
    for path in results_dir.glob("*/episodes.csv"):
        match = pattern.fullmatch(path.parent.name)
        if match:
            found.append((match["group"], int(match["seed"]), path.parent))
    return [(group, folder) for group, _, folder in sorted(found)]


def select_groups(found, groups):
    """Keep the (group, folder) pairs of the named groups, in the order they are named.

    Raises ValueError, listing the groups there are, if a named group has no runs.
    """
    available = list(dict.fromkeys(group for group, _ in found))
    unknown = [group for group in groups if group not in available]
    if unknown:
        raise ValueError(
            f"no runs in group {', '.join(unknown)}. Groups found: {', '.join(available)}"
        )
    return [pair for name in dict.fromkeys(groups) for pair in found if pair[0] == name]


def split_group(group):
    """("Double DQN", "shaped") for the group "ddqn_shaped", or None for a group not named
    <algorithm>_<reward>."""
    algorithm, _, reward = group.partition("_")
    if algorithm in ALGORITHM_NAMES and reward:
        return ALGORITHM_NAMES[algorithm], reward
    return None


def shared_algorithm(groups):
    """The algorithm every group uses ("Double DQN"), or None if they use different ones or a
    group isn't named <algorithm>_<reward>."""
    parts = [split_group(group) for group in groups]
    if not parts or None in parts:
        return None
    algorithms = {algorithm for algorithm, _ in parts}
    return algorithms.pop() if len(algorithms) == 1 else None


def group_label(group, with_algorithm=True):
    """A group's legend label: "Double DQN, shaped", or "shaped" without the algorithm. A group
    not named <algorithm>_<reward> keeps its name."""
    parts = split_group(group)
    if parts is None:
        return group
    algorithm, reward = parts
    return f"{algorithm}, {reward}" if with_algorithm else reward


def main():
    """Parse arguments, read each run's log, and save the comparison chart."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="*", metavar="RUN[=LABEL]", help="Runs to overlay")
    parser.add_argument(
        "--config",
        help="Compare every run of this config, grouped by algorithm and reward (e.g. tiny)",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        metavar="GROUP",
        help="With --config, plot only these groups, in this order "
        "(e.g. ddqn_default ddqn_sparse ddqn_shaped)",
    )
    parser.add_argument(
        "--out",
        help="Image file to write (default: results/comparison_<config>.png with --config, "
        "otherwise results/comparison.png)",
    )
    parser.add_argument("--window", type=int, default=20, help="Episodes per moving average")
    args = parser.parse_args()
    if not args.runs and not args.config:
        parser.error("name some runs, or use --config")
    if args.groups and not args.config:
        parser.error("--groups only works with --config")

    labeled_runs = [parse_run(arg) for arg in args.runs]
    title = ""
    if args.config:
        stem = Path(args.config).stem
        found = config_runs(args.config)
        if not found:
            sys.exit(f"No runs named {stem}_<algorithm>_<reward>_seed<N> in results/")
        if args.groups:
            try:
                found = select_groups(found, args.groups)
            except ValueError as error:
                sys.exit(f"{stem}: {error}")
        # Runs also named on the command line may use another algorithm: keep it in every label
        algorithm = None if args.runs else shared_algorithm({group for group, _ in found})
        labeled_runs += [
            (str(folder), group_label(group, with_algorithm=algorithm is None))
            for group, folder in found
        ]
        title = f"{stem}  ·  {algorithm}" if algorithm else stem

    labeled_logs = []
    for run, label in labeled_runs:
        log = read_log(episodes_csv(run))
        labeled_logs.append((label or log.run_name, log))
    labeled_logs = drop_empty_runs(labeled_logs)
    if not labeled_logs:
        sys.exit("None of these runs has logged an episode yet")

    default_name = f"comparison_{Path(args.config).stem}" if args.config else "comparison"
    out = Path(args.out or RESULTS_DIR / f"{default_name}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_comparison_figure(labeled_logs, out, title=title, window=args.window)
    labels = dict.fromkeys(label for label, _ in labeled_logs)
    print(f"Saved a comparison of {len(labeled_logs)} runs ({'; '.join(labels)}) to {out}")


if __name__ == "__main__":
    main()
