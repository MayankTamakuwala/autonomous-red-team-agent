"""Tests for scripts/train_general.py: a smoke run with track_tried, and validation_seeds."""

import csv

import pytest

from scripts import train_general
from scripts.train_general import DEFAULTS, networks_from_config, train
from src.env.pool import generated_names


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


def _pool_cfg(**extra):
    return {
        **DEFAULTS,
        "pool": {
            "scenarios": ["tiny", "small-linear"],
            "generated": {"hosts": [3, 12], "seeds": [0, 99]},
        },
        "held_out": {"scenarios": ["medium-multi-site"], "generated_seeds": [1000, 1049]},
        **extra,
    }


def test_validation_without_seeds_uses_first_training_networks():
    """Without validation_seeds, validation is the scenarios plus the first training networks."""
    scenarios, generated, validation = networks_from_config(_pool_cfg(validation_generated=5))
    assert validation == scenarios + generated[:5]


def test_validation_seeds_give_separate_networks():
    """validation_seeds builds validation networks from their own seeds, never trained on."""
    scenarios, generated, validation = networks_from_config(_pool_cfg(validation_seeds=[500, 519]))
    assert len(generated) == 100
    assert validation[:2] == scenarios
    assert validation[2:] == generated_names([3, 12], [500, 519])
    assert not set(validation[2:]) & set(generated)


@pytest.mark.parametrize(
    "seeds, match",
    [
        ([90, 110], "training"),
        ([0, 0], "training"),
        ([1049, 1060], "held-out"),
        ([999, 1000], "held-out"),
    ],
)
def test_validation_seeds_must_not_overlap(seeds, match):
    """Training refuses to start if validation seeds overlap training or held-out seeds."""
    with pytest.raises(ValueError, match=match):
        networks_from_config(_pool_cfg(validation_seeds=seeds))


def test_validation_seeds_must_be_a_range():
    """A reversed range would silently give no validation networks, so it is an error."""
    with pytest.raises(ValueError, match="first <= last"):
        networks_from_config(_pool_cfg(validation_seeds=[519, 500]))


def test_validation_seeds_need_generated_pool():
    """validation_seeds without generated networks in the pool is an error."""
    cfg = {**DEFAULTS, "pool": {"scenarios": ["tiny"]}, "validation_seeds": [500, 519]}
    with pytest.raises(ValueError, match="pool.generated"):
        networks_from_config(cfg)


def test_train_refuses_overlapping_validation_seeds(tmp_path, monkeypatch):
    """train() raises before writing anything when validation seeds overlap training seeds."""
    monkeypatch.setattr(train_general, "REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        train(_pool_cfg(validation_seeds=[50, 60], run_name="bad"))
    assert not (tmp_path / "results").exists()
