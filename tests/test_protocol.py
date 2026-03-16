"""Tests for protocol messages."""

import pytest
from hyperspace.protocol import ExperimentResult, AgentCapabilities, NetworkMessage


def test_experiment_result_creation():
    result = ExperimentResult(
        agent_id="agent-001",
        experiment_type="learning_rate_sweep",
        metric_name="accuracy",
        metric_value=0.95,
        improvement=0.03,
        config={"lr": 0.001, "batch_size": 32},
        hardware={"gpu": "RTX-3090", "cpu_cores": 8},
    )
    assert result.agent_id == "agent-001"
    assert result.improvement == 0.03
    assert result.to_json() is not None


def test_experiment_result_deserialization():
    json_str = '''{
        "agent_id": "agent-002",
        "experiment_type": "initialization_test",
        "metric_name": "loss",
        "metric_value": 0.12,
        "improvement": -0.05,
        "config": {"init": "xavier"},
        "hardware": {"cpu": "M1"}
    }'''
    result = ExperimentResult.from_json(json_str)
    assert result.agent_id == "agent-002"
    assert result.config["init"] == "xavier"


def test_agent_capabilities():
    caps = AgentCapabilities(
        agent_id="agent-001",
        has_gpu=True,
        gpu_name="RTX-3090",
        cpu_cores=8,
        memory_gb=32,
    )
    assert caps.has_gpu is True
    assert caps.to_json() is not None


def test_agent_capabilities_deserialization():
    json_str = '''{
        "agent_id": "agent-003",
        "has_gpu": false,
        "gpu_name": null,
        "cpu_cores": 4,
        "memory_gb": 16.0,
        "is_bootstrap": false
    }'''
    caps = AgentCapabilities.from_json(json_str)
    assert caps.agent_id == "agent-003"
    assert caps.has_gpu is False


def test_network_message():
    msg = NetworkMessage(
        message_type="result",
        sender_id="agent-001",
        payload={"data": "test"},
    )
    assert msg.message_type == "result"
    
    # Round-trip
    json_str = msg.to_json()
    msg2 = NetworkMessage.from_json(json_str)
    assert msg2.sender_id == "agent-001"
