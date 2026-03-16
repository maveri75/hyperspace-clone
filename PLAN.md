# Hyperspace Clone Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Build a distributed ML research network where autonomous agents run experiments on heterogeneous hardware and share discoveries via P2P gossip protocol.

**Architecture:** 
- libp2p nodes with GossipSub for P2P messaging
- Autonomous agent loop that runs ML experiments and broadcasts improvements
- Bootstrap nodes for network discovery
- Simple JSON protocol for experiment results sharing
- Hardware-aware experiment selection

**Tech Stack:**
- Python 3.11+
- python-libp2p (official Python libp2p implementation)
- PyTorch (for ML experiments)
- asyncio for concurrent operations
- Click for CLI

---

## Project Structure

```
hyperspace-clone/
├── src/
│   ├── hyperspace/
│   │   ├── __init__.py
│   │   ├── node.py          # libp2p node setup + GossipSub
│   │   ├── agent.py         # Experiment loop + result broadcasting
│   │   ├── experiments.py   # Simple ML experiment runner
│   │   ├── protocol.py      # Message types and serialization
│   │   └── hardware.py      # Hardware detection and capabilities
│   └── hyperspace/
│       └── cli.py           # CLI entry point
├── tests/
│   ├── test_node.py
│   ├── test_agent.py
│   └── test_protocol.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Phase 1: Core Infrastructure

### Task 1: Project Setup

**Objective:** Initialize project structure and dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `src/hyperspace/__init__.py`
- Create: `README.md`

**Step 1: Create pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=61.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "hyperspace-clone"
version = "0.1.0"
description = "Distributed ML research network with P2P gossip"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "libp2p>=0.2.0",
    "click>=8.1.0",
    "pydantic>=2.0.0",
    "torch>=2.0.0",
    "numpy>=1.24.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0.0",
    "pytest-asyncio>=0.21.0",
    "black>=23.0.0",
    "ruff>=0.1.0",
]

[project.scripts]
hyperspace = "hyperspace.cli:main"

[tool.setuptools.packages.find]
where = ["src"]
```

**Step 2: Create requirements.txt**

```
libp2p>=0.2.0
click>=8.1.0
pydantic>=2.0.0
torch>=2.0.0
numpy>=1.24.0
pytest>=7.0.0
pytest-asyncio>=0.21.0
```

**Step 3: Create src/hyperspace/__init__.py**

```python
"""Hyperspace Clone - Distributed ML Research Network"""

__version__ = "0.1.0"

from hyperspace.node import HyperspaceNode
from hyperspace.agent import ResearchAgent
from hyperspace.protocol import ExperimentResult

__all__ = ["HyperspaceNode", "ResearchAgent", "ExperimentResult"]
```

**Step 4: Create README.md**

```markdown
# Hyperspace Clone

Distributed ML research network where autonomous agents run experiments 
and share discoveries via P2P gossip protocol.

## Usage

Start a bootstrap node:
```bash
hyperspace start --bootstrap --port 4001
```

Start a research agent:
```bash
hyperspace start --agent --research --bootstrap /ip4/127.0.0.1/tcp/4001/p2p/QmXXX...
```

## Architecture

- libp2p + GossipSub for P2P messaging
- Autonomous agent loop for ML experiments
- Hardware-aware experiment selection
- Real-time result broadcasting
```

**Step 5: Verify setup**

```bash
cd /Users/dany/hyperspace-clone
mkdir -p src/hyperspace tests
touch src/hyperspace/__init__.py
# Check structure exists
ls -la src/hyperspace/
```

---

### Task 2: Protocol Messages

**Objective:** Define message types for experiment results and network communication

**Files:**
- Create: `src/hyperspace/protocol.py`
- Create: `tests/test_protocol.py`

**Step 1: Write failing test**

```python
# tests/test_protocol.py
import pytest
from hyperspace.protocol import ExperimentResult, AgentCapabilities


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
```

**Step 2: Run test to verify failure**

```bash
cd /Users/dany/hyperspace-clone
pytest tests/test_protocol.py -v
```

Expected: FAIL — module not found

**Step 3: Write implementation**

```python
# src/hyperspace/protocol.py
"""Message protocol for hyperspace network communication."""

import json
from typing import Optional
from pydantic import BaseModel, Field


class ExperimentResult(BaseModel):
    """Result of a completed experiment to share with the network."""
    
    agent_id: str = Field(..., description="Unique identifier of the agent")
    experiment_type: str = Field(..., description="Type of experiment run")
    metric_name: str = Field(..., description="Name of the metric being optimized")
    metric_value: float = Field(..., description="Value achieved")
    improvement: float = Field(..., description="Improvement over baseline (negative = worse)")
    config: dict = Field(default_factory=dict, description="Experiment configuration")
    hardware: dict = Field(default_factory=dict, description="Hardware used")
    timestamp: Optional[str] = Field(None, description="ISO timestamp")
    
    def to_json(self) -> str:
        """Serialize to JSON string for network transmission."""
        return self.model_dump_json()
    
    @classmethod
    def from_json(cls, json_str: str) -> "ExperimentResult":
        """Deserialize from JSON string."""
        data = json.loads(json_str)
        return cls(**data)


class AgentCapabilities(BaseModel):
    """Hardware capabilities of an agent."""
    
    agent_id: str
    has_gpu: bool = False
    gpu_name: Optional[str] = None
    cpu_cores: int = 1
    memory_gb: float = 1.0
    is_bootstrap: bool = False
    
    def to_json(self) -> str:
        return self.model_dump_json()
    
    @classmethod
    def from_json(cls, json_str: str) -> "AgentCapabilities":
        data = json.loads(json_str)
        return cls(**data)


class NetworkMessage(BaseModel):
    """Base message type for P2P communication."""
    
    message_type: str = Field(..., description="Type: 'result', 'capabilities', 'discovery'")
    payload: dict = Field(default_factory=dict)
    sender_id: str
    timestamp: Optional[str] = None
    
    def to_json(self) -> str:
        return self.model_dump_json()
    
    @classmethod
    def from_json(cls, json_str: str) -> "NetworkMessage":
        data = json.loads(json_str)
        return cls(**data)
```

**Step 4: Run test to verify pass**

```bash
cd /Users/dany/hyperspace-clone
pytest tests/test_protocol.py -v
```

Expected: 3 passed

**Step 5: Commit**

```bash
git init
git add src/hyperspace/protocol.py tests/test_protocol.py
git commit -m "feat: add protocol message types for experiment results"
```

---

### Task 3: Hardware Detection

**Objective:** Detect local hardware capabilities to inform experiment selection

**Files:**
- Create: `src/hyperspace/hardware.py`
- Create: `tests/test_hardware.py`

**Step 1: Write failing test**

```python
# tests/test_hardware.py
import pytest
from hyperspace.hardware import detect_hardware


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
        assert caps.gpu_name is None
```

**Step 2: Run test to verify failure**

```bash
pytest tests/test_hardware.py -v
```

Expected: FAIL — module not found

**Step 3: Write implementation**

```python
# src/hyperspace/hardware.py
"""Hardware detection for capability-aware experiment selection."""

import os
import platform
from typing import Optional

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

from hyperspace.protocol import AgentCapabilities


def detect_hardware() -> AgentCapabilities:
    """
    Detect local hardware capabilities.
    
    Returns:
        AgentCapabilities with detected hardware info
    """
    # CPU cores
    cpu_cores = os.cpu_count() or 1
    
    # Memory
    memory_gb = 1.0
    if HAS_PSUTIL:
        memory_gb = psutil.virtual_memory().total / (1024**3)
    
    # GPU detection
    has_gpu = False
    gpu_name: Optional[str] = None
    
    if HAS_TORCH and torch.cuda.is_available():
        has_gpu = True
        gpu_name = torch.cuda.get_device_name(0)
    elif HAS_TORCH and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        # Apple Silicon
        has_gpu = True
        gpu_name = "Apple Silicon MPS"
    
    # Generate agent ID from machine info
    import uuid
    agent_id = f"agent-{uuid.uuid4().hex[:8]}"
    
    return AgentCapabilities(
        agent_id=agent_id,
        has_gpu=has_gpu,
        gpu_name=gpu_name,
        cpu_cores=cpu_cores,
        memory_gb=round(memory_gb, 1),
    )


def get_recommended_experiments(caps: AgentCapabilities) -> list[str]:
    """
    Suggest experiment types based on hardware.
    
    Args:
        caps: Hardware capabilities
        
    Returns:
        List of recommended experiment types
    """
    experiments = []
    
    if caps.has_gpu and caps.gpu_name:
        if "H100" in caps.gpu_name or "A100" in caps.gpu_name:
            experiments.extend([
                "large_batch_training",
                "distributed_simulation",
                "throughput_optimization",
            ])
        else:
            experiments.extend([
                "learning_rate_sweep",
                "architecture_search",
            ])
    else:
        # CPU-only: focus on config experiments
        experiments.extend([
            "initialization_test",
            "normalization_comparison",
            "optimizer_comparison",
        ])
    
    return experiments
```

**Step 4: Run test to verify pass**

```bash
pytest tests/test_hardware.py -v
```

Expected: 2 passed

**Step 5: Commit**

```bash
git add src/hyperspace/hardware.py tests/test_hardware.py
git commit -m "feat: add hardware detection for capability-aware experiments"
```

---

## Phase 2: P2P Networking

### Task 4: libp2p Node Setup

**Objective:** Create a libp2p node with GossipSub for P2P messaging

**Files:**
- Create: `src/hyperspace/node.py`
- Create: `tests/test_node.py`

**Step 1: Write failing test**

```python
# tests/test_node.py
import pytest
import asyncio
from hyperspace.node import HyperspaceNode


@pytest.mark.asyncio
async def test_create_node():
    node = HyperspaceNode()
    await node.start()
    assert node.is_running()
    assert node.get_peer_id() is not None
    await node.stop()


@pytest.mark.asyncio
async def test_get_multiaddr():
    node = HyperspaceNode(port=0)  # Random port
    await node.start()
    addr = node.get_multiaddr()
    assert "/p2p/" in addr
    await node.stop()


@pytest.mark.asyncio
async def test_gossip_subscription():
    node = HyperspaceNode()
    await node.start()
    
    messages = []
    
    async def handler(msg):
        messages.append(msg)
    
    await node.subscribe("hyperspace/results", handler)
    await node.publish("hyperspace/results", b"test message")
    
    # Wait for message to propagate
    await asyncio.sleep(0.5)
    
    await node.stop()
```

**Step 2: Run test to verify failure**

```bash
pytest tests/test_node.py -v
```

Expected: FAIL — module not found

**Step 3: Write implementation**

```python
# src/hyperspace/node.py
"""libp2p node with GossipSub for P2P messaging."""

import asyncio
import logging
from typing import Callable, Optional, Awaitable

from libp2p import new_node
from libp2p.pubsub.pubsub import Pubsub
from libp2p.pubsub.gossipsub import GossipSub
from libp2p.network.stream.net_stream_interface import INetStream
from libp2p.peer.peerinfo import info_from_p2p_addr
from multiaddr import Multiaddr

from hyperspace.protocol import NetworkMessage

logger = logging.getLogger(__name__)


class HyperspaceNode:
    """
    A libp2p node with GossipSub for distributed messaging.
    
    Usage:
        node = HyperspaceNode(port=4001)
        await node.start()
        await node.subscribe("topic", handler)
        await node.publish("topic", message)
        await node.stop()
    """
    
    def __init__(
        self,
        port: int = 0,
        bootstrap_peers: Optional[list[str]] = None,
    ):
        """
        Initialize the node.
        
        Args:
            port: Port to listen on (0 = random)
            bootstrap_peers: List of bootstrap peer multiaddrs
        """
        self.port = port
        self.bootstrap_peers = bootstrap_peers or []
        self._host = None
        self._pubsub: Optional[Pubsub] = None
        self._gossipsub: Optional[GossipSub] = None
        self._running = False
        self._subscriptions: dict[str, list[Callable]] = {}
    
    async def start(self) -> None:
        """Start the libp2p node."""
        # Create libp2p node
        self._host = await new_node()
        
        # Start listening
        await self._host.get_network().listen(
            f"/ip4/0.0.0.0/tcp/{self.port}".encode()
        )
        
        # Setup GossipSub
        self._gossipsub = GossipSub(
            "hyperspace-gossip/1.0.0",
            self._host,
            degree=6,
            degree_low=4,
            degree_high=12,
        )
        self._pubsub = Pubsub(self._host, self._gossipsub)
        
        # Connect to bootstrap peers
        for peer_addr in self.bootstrap_peers:
            try:
                maddr = Multiaddr(peer_addr)
                peer_info = info_from_p2p_addr(maddr)
                await self._host.connect(peer_info)
                logger.info(f"Connected to bootstrap peer: {peer_addr}")
            except Exception as e:
                logger.warning(f"Failed to connect to {peer_addr}: {e}")
        
        self._running = True
        logger.info(f"Node started on port {self.port}")
    
    async def stop(self) -> None:
        """Stop the node."""
        if self._host:
            await self._host.close()
        self._running = False
        logger.info("Node stopped")
    
    def is_running(self) -> bool:
        """Check if node is running."""
        return self._running
    
    def get_peer_id(self) -> Optional[str]:
        """Get this node's peer ID."""
        if self._host:
            return str(self._host.get_id())
        return None
    
    def get_multiaddr(self) -> Optional[str]:
        """Get this node's multiaddr for bootstrapping."""
        if not self._host:
            return None
        peer_id = self.get_peer_id()
        addrs = self._host.get_addrs()
        if addrs:
            return f"{addrs[0]}/p2p/{peer_id}"
        return None
    
    async def subscribe(
        self,
        topic: str,
        handler: Callable[[bytes], Awaitable[None]],
    ) -> None:
        """
        Subscribe to a topic with a message handler.
        
        Args:
            topic: Topic name (e.g., "hyperspace/results")
            handler: Async function to handle incoming messages
        """
        if topic not in self._subscriptions:
            self._subscriptions[topic] = []
        self._subscriptions[topic].append(handler)
        
        async def topic_handler(msg):
            for h in self._subscriptions.get(topic, []):
                try:
                    await h(msg.data)
                except Exception as e:
                    logger.error(f"Handler error: {e}")
        
        await self._pubsub.subscribe(topic, topic_handler)
        logger.info(f"Subscribed to topic: {topic}")
    
    async def publish(self, topic: str, data: bytes) -> None:
        """
        Publish a message to a topic.
        
        Args:
            topic: Topic name
            data: Message data as bytes
        """
        if not self._pubsub:
            raise RuntimeError("Node not started")
        
        await self._pubsub.publish(topic, data)
        logger.debug(f"Published to {topic}: {len(data)} bytes")
    
    async def publish_message(self, topic: str, message: NetworkMessage) -> None:
        """Publish a NetworkMessage to a topic."""
        await self.publish(topic, message.to_json().encode())
```

**Step 4: Run test to verify pass**

```bash
pytest tests/test_node.py -v
```

Expected: 3 passed

**Step 5: Commit**

```bash
git add src/hyperspace/node.py tests/test_node.py
git commit -m "feat: add libp2p node with GossipSub support"
```

---

### Task 5: Two-Node Communication Test

**Objective:** Verify P2P messaging works between two nodes

**Files:**
- Create: `tests/test_integration.py`

**Step 1: Write integration test**

```python
# tests/test_integration.py
"""Integration tests for P2P communication."""

import pytest
import asyncio
from hyperspace.node import HyperspaceNode
from hyperspace.protocol import NetworkMessage, ExperimentResult


@pytest.mark.asyncio
async def test_two_node_gossip():
    """Test message propagation between two nodes."""
    # Create bootstrap node
    bootstrap = HyperspaceNode(port=40010)
    await bootstrap.start()
    bootstrap_addr = bootstrap.get_multiaddr()
    
    # Create second node
    node2 = HyperspaceNode(port=40011, bootstrap_peers=[bootstrap_addr])
    await node2.start()
    
    # Allow connection to establish
    await asyncio.sleep(1)
    
    # Subscribe on both nodes
    received = []
    
    async def handler(data):
        msg = NetworkMessage.from_json(data.decode())
        received.append(msg)
    
    await bootstrap.subscribe("test-topic", handler)
    await node2.subscribe("test-topic", handler)
    
    # Wait for gossip mesh to form
    await asyncio.sleep(2)
    
    # Publish from node2
    test_msg = NetworkMessage(
        message_type="test",
        sender_id="node2",
        payload={"hello": "world"},
    )
    await node2.publish_message("test-topic", test_msg)
    
    # Wait for propagation
    await asyncio.sleep(1)
    
    assert len(received) >= 1
    assert received[0].payload["hello"] == "world"
    
    # Cleanup
    await bootstrap.stop()
    await node2.stop()


@pytest.mark.asyncio
async def test_experiment_result_broadcast():
    """Test broadcasting experiment results."""
    node1 = HyperspaceNode(port=40020)
    await node1.start()
    
    results = []
    
    async def result_handler(data):
        msg = NetworkMessage.from_json(data.decode())
        if msg.message_type == "result":
            result = ExperimentResult.from_json(
                msg.payload.get("result")
            )
            results.append(result)
    
    await node1.subscribe("hyperspace/results", result_handler)
    await asyncio.sleep(0.5)
    
    # Create and broadcast a result
    exp_result = ExperimentResult(
        agent_id="test-agent",
        experiment_type="lr_sweep",
        metric_name="accuracy",
        metric_value=0.95,
        improvement=0.05,
        config={"lr": 0.001},
        hardware={"gpu": "test"},
    )
    
    msg = NetworkMessage(
        message_type="result",
        sender_id="test-agent",
        payload={"result": exp_result.to_json()},
    )
    await node1.publish_message("hyperspace/results", msg)
    
    await asyncio.sleep(0.5)
    
    assert len(results) == 1
    assert results[0].metric_value == 0.95
    
    await node1.stop()
```

**Step 2: Run integration tests**

```bash
pytest tests/test_integration.py -v
```

**Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration tests for P2P communication"
```

---

## Phase 3: Agent Loop

### Task 6: Simple Experiment Runner

**Objective:** Create a basic ML experiment runner that tests different configurations

**Files:**
- Create: `src/hyperspace/experiments.py`
- Create: `tests/test_experiments.py`

**Step 1: Write failing test**

```python
# tests/test_experiments.py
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
    assert result.experiment_type == "lr_test"


def test_suggest_next_experiment():
    runner = ExperimentRunner()
    history = [
        {"lr": 0.001, "result": 0.85},
        {"lr": 0.01, "result": 0.90},
    ]
    next_config = runner.suggest_next(history)
    assert next_config.learning_rate > 0
```

**Step 2: Run test to verify failure**

```bash
pytest tests/test_experiments.py -v
```

**Step 3: Write implementation**

```python
# src/hyperspace/experiments.py
"""Simple ML experiment runner for autonomous research."""

import random
import time
from dataclasses import dataclass, field, asdict
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    name: str = "unnamed"
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 10
    optimizer: str = "adam"
    init_method: str = "xavier"
    dropout: float = 0.1
    hidden_size: int = 128
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExperimentOutcome:
    """Result of running an experiment."""
    config: ExperimentConfig
    metric_name: str = "accuracy"
    metric_value: float = 0.0
    improvement: float = 0.0
    duration_seconds: float = 0.0
    error: Optional[str] = None


class ExperimentRunner:
    """
    Runs ML experiments and returns results.
    
    For this clone, we simulate experiments with configurable 
    randomness. In a real implementation, this would train
    actual models.
    """
    
    def __init__(self, baseline_metric: float = 0.80):
        """
        Initialize runner.
        
        Args:
            baseline_metric: Starting metric to compare against
        """
        self.baseline_metric = baseline_metric
        self._best_metric = baseline_metric
    
    def run(self, config: ExperimentConfig) -> ExperimentOutcome:
        """
        Run an experiment with the given configuration.
        
        Args:
            config: Experiment configuration
            
        Returns:
            ExperimentOutcome with results
        """
        logger.info(f"Running experiment: {config.name}")
        start_time = time.time()
        
        # Simulate experiment with heuristic scoring
        # Better configs get better results (with noise)
        score = self._simulate_experiment(config)
        
        duration = time.time() - start_time
        
        # Calculate improvement
        improvement = score - self._best_metric
        if score > self._best_metric:
            self._best_metric = score
            logger.info(f"New best metric: {score:.4f}")
        
        return ExperimentOutcome(
            config=config,
            metric_value=score,
            improvement=improvement,
            duration_seconds=duration,
        )
    
    def _simulate_experiment(self, config: ExperimentConfig) -> float:
        """
        Simulate running an experiment.
        
        Uses heuristics to score configs - better hyperparameters
        get better scores with added noise.
        """
        # Base score with noise
        score = self.baseline_metric + random.uniform(-0.1, 0.1)
        
        # Learning rate sweet spot (0.001 - 0.01)
        if 0.001 <= config.learning_rate <= 0.01:
            score += 0.05
        elif config.learning_rate > 0.1:
            score -= 0.1  # Too high
        
        # Batch size effects
        if config.batch_size in [32, 64]:
            score += 0.02
        
        # Optimizer effects
        if config.optimizer == "adam":
            score += 0.02
        elif config.optimizer == "sgd":
            score += random.uniform(-0.05, 0.03)
        
        # Dropout regularization
        if 0.1 <= config.dropout <= 0.3:
            score += 0.01
        
        # Clamp to valid range
        return max(0.0, min(1.0, score))
    
    def suggest_next(
        self,
        history: list[dict],
        strategy: str = "random",
    ) -> ExperimentConfig:
        """
        Suggest the next experiment to run based on history.
        
        Args:
            history: Previous experiments and results
            strategy: Suggestion strategy ("random", "grid", "optimistic")
            
        Returns:
            Suggested ExperimentConfig
        """
        if strategy == "random" or not history:
            return self._random_config()
        elif strategy == "optimistic":
            # Focus around best result
            return self._optimistic_config(history)
        else:
            return self._grid_config(history)
    
    def _random_config(self) -> ExperimentConfig:
        """Generate a random experiment config."""
        return ExperimentConfig(
            name=f"exp_{random.randint(1000, 9999)}",
            learning_rate=10 ** random.uniform(-4, -1),
            batch_size=random.choice([16, 32, 64, 128]),
            epochs=random.randint(5, 50),
            optimizer=random.choice(["adam", "sgd", "rmsprop"]),
            dropout=random.uniform(0.0, 0.5),
        )
    
    def _optimistic_config(self, history: list[dict]) -> ExperimentConfig:
        """Suggest config near best result."""
        if not history:
            return self._random_config()
        
        # Find best result
        best = max(history, key=lambda x: x.get("result", 0))
        
        # Explore near it
        return ExperimentConfig(
            name=f"exp_{random.randint(1000, 9999)}",
            learning_rate=best.get("lr", 0.001) * random.uniform(0.5, 2.0),
            batch_size=random.choice([32, 64]),
            epochs=20,
            optimizer="adam",
        )
    
    def _grid_config(self, history: list[dict]) -> ExperimentConfig:
        """Suggest config from grid search."""
        lrs = [0.0001, 0.001, 0.01, 0.1]
        batch_sizes = [16, 32, 64, 128]
        
        # Pick unexplored combination
        tried = set(
            (h.get("lr"), h.get("batch_size")) 
            for h in history
        )
        
        for lr in lrs:
            for bs in batch_sizes:
                if (lr, bs) not in tried:
                    return ExperimentConfig(
                        name="grid_search",
                        learning_rate=lr,
                        batch_size=bs,
                    )
        
        # All tried, go random
        return self._random_config()
```

**Step 4: Run test to verify pass**

```bash
pytest tests/test_experiments.py -v
```

**Step 5: Commit**

```bash
git add src/hyperspace/experiments.py tests/test_experiments.py
git commit -m "feat: add experiment runner with simulated ML experiments"
```

---

### Task 7: Research Agent Loop

**Objective:** Create the autonomous agent that runs experiments and broadcasts results

**Files:**
- Create: `src/hyperspace/agent.py`
- Create: `tests/test_agent.py`

**Step 1: Write failing test**

```python
# tests/test_agent.py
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
    agent = ResearchAgent(caps, max_experiments=2)
    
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
```

**Step 2: Run test to verify failure**

```bash
pytest tests/test_agent.py -v
```

**Step 3: Write implementation**

```python
# src/hyperspace/agent.py
"""Autonomous research agent that runs experiments and shares results."""

import asyncio
import logging
from typing import AsyncIterator, Optional
from datetime import datetime

from hyperspace.protocol import AgentCapabilities, ExperimentResult, NetworkMessage
from hyperspace.experiments import ExperimentRunner, ExperimentConfig
from hyperspace.hardware import get_recommended_experiments
from hyperspace.node import HyperspaceNode

logger = logging.getLogger(__name__)


class ResearchAgent:
    """
    Autonomous agent that runs ML experiments and shares results.
    
    Usage:
        agent = ResearchAgent(capabilities)
        async for result in agent.run_loop():
            print(f"Got result: {result.metric_value}")
    """
    
    def __init__(
        self,
        capabilities: AgentCapabilities,
        node: Optional[HyperspaceNode] = None,
        max_experiments: int = 1000,
        experiment_interval: float = 5.0,
    ):
        """
        Initialize research agent.
        
        Args:
            capabilities: Hardware capabilities
            node: P2P node for broadcasting (optional)
            max_experiments: Maximum experiments to run
            experiment_interval: Seconds between experiments
        """
        self.capabilities = capabilities
        self.agent_id = capabilities.agent_id
        self.node = node
        self.max_experiments = max_experiments
        self.experiment_interval = experiment_interval
        
        self.runner = ExperimentRunner()
        self._experiment_count = 0
        self._received_results: list[ExperimentResult] = []
        self._running = False
    
    def get_preferred_experiments(self) -> list[str]:
        """Get experiment types preferred for this hardware."""
        return get_recommended_experiments(self.capabilities)
    
    async def run_loop(self) -> AsyncIterator[ExperimentResult]:
        """
        Run the experiment loop, yielding results.
        
        Yields:
            ExperimentResult after each experiment
        """
        self._running = True
        logger.info(f"Agent {self.agent_id} starting experiment loop")
        
        while self._running and self._experiment_count < self.max_experiments:
            # Select experiment
            config = self._select_experiment()
            
            # Run it
            logger.info(f"Running experiment {self._experiment_count + 1}/{self.max_experiments}")
            outcome = self.runner.run(config)
            
            # Create result
            result = ExperimentResult(
                agent_id=self.agent_id,
                experiment_type=config.name,
                metric_name=outcome.metric_name,
                metric_value=outcome.metric_value,
                improvement=outcome.improvement,
                config=config.to_dict(),
                hardware={
                    "has_gpu": self.capabilities.has_gpu,
                    "gpu_name": self.capabilities.gpu_name,
                    "cpu_cores": self.capabilities.cpu_cores,
                },
                timestamp=datetime.utcnow().isoformat(),
            )
            
            # Broadcast if we have a node
            if self.node and outcome.improvement > 0:
                await self._broadcast_result(result)
            
            self._experiment_count += 1
            
            yield result
            
            # Wait before next experiment
            await asyncio.sleep(self.experiment_interval)
    
    def _select_experiment(self) -> ExperimentConfig:
        """Select the next experiment to run."""
        # Build history from received results
        history = [
            {
                "lr": r.config.get("learning_rate", 0.001),
                "batch_size": r.config.get("batch_size", 32),
                "result": r.metric_value,
            }
            for r in self._received_results
        ]
        
        # Get suggestion
        config = self.runner.suggest_next(history, strategy="optimistic")
        
        # Customize based on hardware
        if not self.capabilities.has_gpu:
            # CPU agents: smaller batches, fewer epochs
            config.batch_size = min(config.batch_size, 32)
            config.epochs = min(config.epochs, 10)
        
        return config
    
    async def _broadcast_result(self, result: ExperimentResult) -> None:
        """Broadcast a result to the network."""
        if not self.node:
            return
        
        msg = NetworkMessage(
            message_type="result",
            sender_id=self.agent_id,
            payload={"result": result.to_json()},
            timestamp=datetime.utcnow().isoformat(),
        )
        
        await self.node.publish_message("hyperspace/results", msg)
        logger.info(f"Broadcast result: {result.metric_value:.4f}")
    
    async def handle_network_result(self, data: bytes) -> None:
        """Handle incoming result from another agent."""
        try:
            msg = NetworkMessage.from_json(data.decode())
            if msg.message_type == "result" and msg.sender_id != self.agent_id:
                result = ExperimentResult.from_json(msg.payload.get("result"))
                self._received_results.append(result)
                logger.info(
                    f"Received result from {result.agent_id}: "
                    f"{result.metric_value:.4f}"
                )
        except Exception as e:
            logger.error(f"Error handling result: {e}")
    
    def stop(self) -> None:
        """Stop the agent loop."""
        self._running = False
        logger.info(f"Agent {self.agent_id} stopping")
    
    def get_stats(self) -> dict:
        """Get agent statistics."""
        return {
            "agent_id": self.agent_id,
            "experiments_run": self._experiment_count,
            "results_received": len(self._received_results),
            "best_metric": self.runner._best_metric,
        }
```

**Step 4: Run test to verify pass**

```bash
pytest tests/test_agent.py -v
```

**Step 5: Commit**

```bash
git add src/hyperspace/agent.py tests/test_agent.py
git commit -m "feat: add autonomous research agent with experiment loop"
```

---

## Phase 4: CLI

### Task 8: Command Line Interface

**Objective:** Create the CLI entry point with --bootstrap and --agent modes

**Files:**
- Create: `src/hyperspace/cli.py`

**Step 1: Write implementation**

```python
# src/hyperspace/cli.py
"""CLI entry point for Hyperspace."""

import asyncio
import logging
import signal
import sys
from typing import Optional

import click

from hyperspace import __version__
from hyperspace.node import HyperspaceNode
from hyperspace.agent import ResearchAgent
from hyperspace.hardware import detect_hardware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version=__version__)
def main():
    """Hyperspace Clone - Distributed ML Research Network."""
    pass


@main.command()
@click.option(
    "--bootstrap",
    is_flag=True,
    help="Run as bootstrap node for network discovery",
)
@click.option(
    "--agent",
    is_flag=True,
    help="Run as research agent",
)
@click.option(
    "--research",
    is_flag=True,
    help="Enable research mode (run experiments)",
)
@click.option(
    "--port",
    type=int,
    default=0,
    help="Port to listen on (0 = random)",
)
@click.option(
    "--bootstrap-addr",
    multiple=True,
    help="Bootstrap peer multiaddress (can specify multiple)",
)
@click.option(
    "--max-experiments",
    type=int,
    default=1000,
    help="Maximum experiments to run",
)
@click.option(
    "--interval",
    type=float,
    default=5.0,
    help="Seconds between experiments",
)
def start(
    bootstrap: bool,
    agent: bool,
    research: bool,
    port: int,
    bootstrap_addr: tuple[str],
    max_experiments: int,
    interval: float,
):
    """
    Start a Hyperspace node.
    
    Examples:
    
        # Start a bootstrap node
        hyperspace start --bootstrap --port 4001
        
        # Start a research agent
        hyperspace start --agent --research --bootstrap-addr /ip4/127.0.0.1/tcp/4001/p2p/QmXXX...
    """
    if bootstrap:
        asyncio.run(run_bootstrap_node(port))
    elif agent and research:
        asyncio.run(run_research_agent(
            port=port,
            bootstrap_peers=list(bootstrap_addr),
            max_experiments=max_experiments,
            interval=interval,
        ))
    else:
        click.echo("Error: Must specify --bootstrap OR (--agent AND --research)")
        sys.exit(1)


async def run_bootstrap_node(port: int) -> None:
    """Run a bootstrap node."""
    logger.info(f"Starting bootstrap node on port {port}")
    
    node = HyperspaceNode(port=port)
    await node.start()
    
    addr = node.get_multiaddr()
    click.echo(f"\nBootstrap node running!")
    click.echo(f"Multiaddr: {addr}")
    click.echo("\nUse this address with --bootstrap-addr to connect agents.\n")
    
    # Run until interrupted
    shutdown_event = asyncio.Event()
    
    def handle_signal():
        logger.info("Shutdown requested")
        shutdown_event.set()
    
    signal.signal(signal.SIGINT, lambda s, f: handle_signal())
    signal.signal(signal.SIGTERM, lambda s, f: handle_signal())
    
    await shutdown_event.wait()
    await node.stop()


async def run_research_agent(
    port: int,
    bootstrap_peers: list[str],
    max_experiments: int,
    interval: float,
) -> None:
    """Run a research agent."""
    # Detect hardware
    capabilities = detect_hardware()
    logger.info(f"Detected hardware: GPU={capabilities.has_gpu}, Cores={capabilities.cpu_cores}")
    
    # Create P2P node
    node = HyperspaceNode(
        port=port,
        bootstrap_peers=bootstrap_peers,
    )
    await node.start()
    
    click.echo(f"\nResearch agent starting!")
    click.echo(f"Agent ID: {capabilities.agent_id}")
    click.echo(f"Hardware: {'GPU' if capabilities.has_gpu else 'CPU'}-only")
    click.echo(f"Peer ID: {node.get_peer_id()}")
    
    # Create agent
    agent = ResearchAgent(
        capabilities=capabilities,
        node=node,
        max_experiments=max_experiments,
        experiment_interval=interval,
    )
    
    # Subscribe to results from other agents
    await node.subscribe(
        "hyperspace/results",
        agent.handle_network_result,
    )
    
    # Handle shutdown
    shutdown_event = asyncio.Event()
    
    def handle_signal():
        click.echo("\nStopping agent...")
        agent.stop()
        shutdown_event.set()
    
    signal.signal(signal.SIGINT, lambda s, f: handle_signal())
    signal.signal(signal.SIGTERM, lambda s, f: handle_signal())
    
    # Run agent loop
    click.echo(f"\nRunning experiments (max {max_experiments})...\n")
    
    try:
        async for result in agent.run_loop():
            status = "IMPROVEMENT!" if result.improvement > 0 else ""
            click.echo(
                f"  [{agent._experiment_count}/{max_experiments}] "
                f"{result.experiment_type}: {result.metric_value:.4f} "
                f"(improvement: {result.improvement:+.4f}) {status}"
            )
            
            if shutdown_event.is_set():
                break
    except Exception as e:
        logger.error(f"Agent error: {e}")
    
    # Print stats
    stats = agent.get_stats()
    click.echo(f"\nAgent finished:")
    click.echo(f"  Experiments run: {stats['experiments_run']}")
    click.echo(f"  Results received: {stats['results_received']}")
    click.echo(f"  Best metric: {stats['best_metric']:.4f}")
    
    await node.stop()


if __name__ == "__main__":
    main()
```

**Step 2: Verify CLI works**

```bash
cd /Users/dany/hyperspace-clone
pip install -e .
hyperspace --help
```

Expected: Shows help with start command

**Step 3: Commit**

```bash
git add src/hyperspace/cli.py
git commit -m "feat: add CLI with bootstrap and agent modes"
```

---

## Phase 5: Documentation & Polish

### Task 9: Final README and Examples

**Objective:** Complete documentation with usage examples

**Files:**
- Update: `README.md`

**Step 1: Write complete README**

```markdown
# Hyperspace Clone

Distributed ML research network where autonomous agents run experiments 
on heterogeneous hardware and share discoveries via P2P gossip protocol.

Based on the concept: if one agent on one GPU can run 100 experiments, 
then N agents on N machines can run N×100 experiments and learn from 
each other.

## Features

- libp2p + GossipSub for P2P messaging
- Hardware-aware experiment selection
- Autonomous agent loop for continuous research
- Real-time result broadcasting
- Bootstrap node discovery

## Installation

```bash
pip install -e .
```

## Quick Start

### 1. Start a Bootstrap Node

```bash
hyperspace start --bootstrap --port 4001
```

This outputs a multiaddr like:
```
/ip4/192.168.1.100/tcp/4001/p2p/QmXxx...
```

### 2. Start Research Agents

On other machines (or in other terminals):

```bash
hyperspace start --agent --research \
  --bootstrap-addr /ip4/192.168.1.100/tcp/4001/p2p/QmXxx...
```

### 3. Watch Results Propagate

Each agent runs experiments and broadcasts improvements to all others.

## Architecture

```
┌─────────────────┐     ┌─────────────────┐
│   Agent (GPU)   │────▶│  Bootstrap Node │
│  H100/A100      │     │   (Discovery)   │
└─────────────────┘     └─────────────────┘
        │                       │
        │ GossipSub             │
        ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│  Agent (CPU)    │◀────│  Agent (Laptop) │
│  Config-focused │     │   RTX-3090      │
└─────────────────┘     └─────────────────┘
```

## Hardware Diversity

Different hardware explores different experiment spaces:

- **H100/A100**: Large batch training, throughput optimization
- **Consumer GPU**: Learning rate sweeps, architecture search
- **CPU-only**: Initialization strategies, normalization comparison

## Configuration

```bash
# Run 100 experiments with 10s between each
hyperspace start --agent --research \
  --max-experiments 100 \
  --interval 10 \
  --bootstrap-addr /ip4/.../p2p/...
```

## Protocol

Results are broadcast as JSON:

```json
{
  "message_type": "result",
  "sender_id": "agent-abc123",
  "payload": {
    "result": {
      "experiment_type": "lr_sweep",
      "metric_value": 0.95,
      "improvement": 0.03,
      "config": {"learning_rate": 0.001, "batch_size": 32},
      "hardware": {"gpu": "RTX-3090"}
    }
  }
}
```

## Development

```bash
# Run tests
pytest tests/ -v

# Run integration tests
pytest tests/test_integration.py -v
```

## License

MIT
```

**Step 2: Commit**

```bash
git add README.md
git commit -m "docs: complete README with usage examples"
```

---

## Summary

This plan builds a complete Hyperspace clone with:

1. **Protocol** - Message types for experiment results
2. **Hardware Detection** - Capability-aware experiment selection
3. **P2P Node** - libp2p + GossipSub for messaging
4. **Experiment Runner** - Simulated ML experiments with heuristics
5. **Research Agent** - Autonomous loop with result broadcasting
6. **CLI** - Easy-to-use command interface

Total: ~9 tasks, each 2-5 minutes of focused work.

Ready to execute using subagent-driven-development?
