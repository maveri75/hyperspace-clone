"""Tests for hardware detection."""

import pytest
from hyperspace.hardware import detect_hardware, get_recommended_experiments
from hyperspace.protocol import AgentCapabilities


def test_detect_hardware_returns_capabilities():
    caps = detect_hardware()
    assert caps.cpu_cores > 0
    assert caps.memory_gb > 0
    assert isinstance(caps.has_gpu, bool)


def test_detect_hardware_with_gpu():
    """Test GPU detection - may be None on CPU-only machines."""
    caps = detect_hardware()
    if caps.has_gpu:
        assert caps.gpu_name is not None
    else:
        # CPU-only machine
        assert caps.gpu_name is None or caps.gpu_name == "Apple Silicon MPS"


def test_get_recommended_experiments_gpu():
    caps = AgentCapabilities(
        agent_id="test",
        has_gpu=True,
        gpu_name="RTX-3090",
    )
    exps = get_recommended_experiments(caps)
    assert len(exps) > 0
    assert "learning_rate_sweep" in exps or "architecture_search" in exps


def test_get_recommended_experiments_cpu():
    caps = AgentCapabilities(
        agent_id="test",
        has_gpu=False,
    )
    exps = get_recommended_experiments(caps)
    assert len(exps) > 0
    # CPU agents should focus on config experiments
    assert "initialization_test" in exps or "optimizer_comparison" in exps


def test_get_recommended_experiments_h100():
    caps = AgentCapabilities(
        agent_id="test",
        has_gpu=True,
        gpu_name="NVIDIA H100",
    )
    exps = get_recommended_experiments(caps)
    assert "large_batch_training" in exps
