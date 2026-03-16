"""Tests for experiment runner."""

import pytest
from hyperspace.experiments import ExperimentRunner, ExperimentConfig


def test_create_experiment_config():
    config = ExperimentConfig(
        name="lr_test",
        learning_rate=0.001,
        batch_size=32,
        epochs=10,
    )
    assert config.learning_rate == 0.001
    assert config.to_dict() is not None
    assert "name" in config.to_dict()


def test_run_simple_experiment():
    runner = ExperimentRunner()
    config = ExperimentConfig(
        name="quick_test",
        learning_rate=0.01,
        batch_size=16,
        epochs=1,
    )
    result = runner.run(config)
    assert result.metric_value > 0
    assert result.metric_value <= 1.0
    assert result.config.name == "quick_test"


def test_suggest_next_experiment_random():
    runner = ExperimentRunner()
    config = runner.suggest_next([], strategy="random")
    assert config.learning_rate > 0
    assert config.batch_size > 0


def test_suggest_next_experiment_optimistic():
    runner = ExperimentRunner()
    history = [
        {"lr": 0.001, "batch_size": 32, "result": 0.85},
        {"lr": 0.01, "batch_size": 32, "result": 0.90},
    ]
    next_config = runner.suggest_next(history, strategy="optimistic")
    assert next_config.learning_rate > 0


def test_good_config_scores_better():
    """Test that 'good' hyperparameters get better scores on average."""
    runner = ExperimentRunner(baseline_metric=0.80)
    
    # Good config: lr in sweet spot, adam, good batch size
    good_config = ExperimentConfig(
        name="good",
        learning_rate=0.005,  # In sweet spot
        batch_size=32,
        optimizer="adam",
        dropout=0.2,
    )
    
    # Bad config: lr too high
    bad_config = ExperimentConfig(
        name="bad",
        learning_rate=0.5,  # Too high
        batch_size=16,
        optimizer="sgd",
        dropout=0.5,
    )
    
    # Run multiple times to average out noise
    good_scores = [runner.run(good_config).metric_value for _ in range(10)]
    bad_scores = [runner.run(bad_config).metric_value for _ in range(10)]
    
    avg_good = sum(good_scores) / len(good_scores)
    avg_bad = sum(bad_scores) / len(bad_scores)
    
    assert avg_good > avg_bad


def test_improvement_tracking():
    runner = ExperimentRunner(baseline_metric=0.80)
    
    # First experiment sets the bar
    config1 = ExperimentConfig(name="exp1", learning_rate=0.01, batch_size=32)
    result1 = runner.run(config1)
    
    # If result1 is better than baseline, improvement should be positive
    if result1.metric_value > 0.80:
        assert result1.improvement > 0
