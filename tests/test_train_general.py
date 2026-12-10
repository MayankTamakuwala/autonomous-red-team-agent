"""Smoke test for scripts/train_general.py with the tried-action features (track_tried)."""

import csv

from scripts import train_general
from scripts.train_general import DEFAULTS, train


def test_train_with_track_tried(tmp_path, monkeypatch):
    """A short run with track_tried trains, tests, and saves a checkpoint for the wider rows."""
    monkeypatch.setattr(train_general, "REPO_ROOT", tmp_path)
    cfg = {
        **DEFAULTS,
        "track_tried": True,
        "total_steps": 300,
        "learning_starts": 50,
        "eval_every": 2,
        "test_max_steps": 20,
        "max_episode_steps": 50,
        "run_name": "smoke",
    }
    train(cfg)
    with open(tmp_path / "results" / "smoke" / "tests.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) > 0
    assert (tmp_path / "checkpoints" / "smoke.pt").exists()
