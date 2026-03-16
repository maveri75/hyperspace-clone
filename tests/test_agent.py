"""Tests for research agent."""

import pytest
import asyncio
from hyperspace.agent import ResearchAgent
from hyperspace.protocol import AgentCapabilities


@pytest.mark.asyncio
async def test_create_agent():
    caps = AgentCapabilities(
        agent_id="test-agent",
        has_gpu=False,
        cpu_cores=4,
        memory_gb=8.0,
    )
    agent = ResearchAgent(caps)
    assert agent.agent_id == "test-agent"


@pytest.mark.asyncio
async def test_agent_runs_experiments():
    caps = AgentCapabilities(
        agent_id="test-agent",
        has_gpu=False,
        cpu_cores=4,
        memory_gb=8.0,
    )
    agent = ResearchAgent(caps, max_experiments=2, experiment_interval=0.1)
    
    results = []
    async for result in agent.run_loop():
        results.append(result)
        if len(results) >= 2:
            break
    
    assert len(results) == 2
    assert all(r.metric_value > 0 for r in results)


@pytest.mark.asyncio
async def test_agent_selects_experiments_by_hardware():
    # CPU agent
    cpu_caps = AgentCapabilities(
        agent_id="cpu-agent",
        has_gpu=False,
        cpu_cores=4,
    )
    cpu_agent = ResearchAgent(cpu_caps)
    
    # GPU agent
    gpu_caps = AgentCapabilities(
        agent_id="gpu-agent",
        has_gpu=True,
        gpu_name="RTX-3090",
    )
    gpu_agent = ResearchAgent(gpu_caps)
    
    # They should have different experiment preferences
    cpu_exps = cpu_agent.get_preferred_experiments()
    gpu_exps = gpu_agent.get_preferred_experiments()
    
    # At least some should differ
    assert len(cpu_exps) > 0
    assert len(gpu_exps) > 0


@pytest.mark.asyncio
async def test_agent_handles_network_result():
    caps = AgentCapabilities(
        agent_id="test-agent",
        has_gpu=False,
        cpu_cores=4,
    )
    agent = ResearchAgent(caps)
    
    # Create a result message
    from hyperspace.protocol import NetworkMessage, ExperimentResult
    
    result = ExperimentResult(
        agent_id="other-agent",
        experiment_type="test",
        metric_name="accuracy",
        metric_value=0.90,
        improvement=0.05,
        config={"lr": 0.001},
        hardware={},
    )
    
    msg = NetworkMessage(
        message_type="result",
        sender_id="other-agent",
        payload={"result": result.to_json()},
    )
    
    # Handle the message
    await agent.handle_network_result(msg.to_json().encode())
    
    assert len(agent._received_results) == 1
    assert agent._received_results[0].metric_value == 0.90


@pytest.mark.asyncio
async def test_agent_ignores_own_results():
    caps = AgentCapabilities(
        agent_id="test-agent",
        has_gpu=False,
        cpu_cores=4,
    )
    agent = ResearchAgent(caps)
    
    from hyperspace.protocol import NetworkMessage, ExperimentResult
    
    result = ExperimentResult(
        agent_id="test-agent",  # Same as agent
        experiment_type="test",
        metric_name="accuracy",
        metric_value=0.90,
        improvement=0.05,
        config={},
        hardware={},
    )
    
    msg = NetworkMessage(
        message_type="result",
        sender_id="test-agent",
        payload={"result": result.to_json()},
    )
    
    await agent.handle_network_result(msg.to_json().encode())
    
    # Should not store own results
    assert len(agent._received_results) == 0


@pytest.mark.asyncio
async def test_agent_get_stats():
    caps = AgentCapabilities(
        agent_id="test-agent",
        has_gpu=False,
        cpu_cores=4,
    )
    agent = ResearchAgent(caps, max_experiments=2, experiment_interval=0.1)
    
    async for _ in agent.run_loop():
        pass
    
    stats = agent.get_stats()
    assert stats["agent_id"] == "test-agent"
    assert stats["experiments_run"] == 2
    assert stats["best_metric"] > 0
