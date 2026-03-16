# Hyperspace Clone

Distributed ML research network where autonomous agents run experiments 
on heterogeneous hardware and share discoveries via P2P gossip protocol.

Based on the concept: if one agent on one GPU can run 100 experiments, 
then N agents on N machines can run N×100 experiments and learn from 
each other.

## Features

- **libp2p + GossipSub** for P2P messaging
- **Hardware-aware** experiment selection (GPU vs CPU paths)
- **Autonomous agent loop** for continuous research
- **Real-time result broadcasting** across the network
- **Bootstrap node** discovery

## Installation

```bash
cd hyperspace-clone
pip install .
```

### Dependencies

Requires:
- Python 3.9+
- gmp (for crypto): `brew install gmp` on macOS

## Quick Start

### 1. Start a Bootstrap Node

```bash
python3 -m hyperspace.cli start --bootstrap --port 4001
```

This outputs a multiaddr like:
```
/ip4/192.168.1.100/tcp/4001/p2p/QmXxx...
```

### 2. Start Research Agents

On other machines (or in other terminals):

```bash
python3 -m hyperspace.cli start --agent --research \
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

| Hardware | Experiment Focus |
|----------|-----------------|
| H100/A100 | Large batch training, throughput optimization |
| Consumer GPU | Learning rate sweeps, architecture search |
| CPU-only | Initialization strategies, normalization comparison |

## CLI Options

```bash
# Bootstrap node
python3 -m hyperspace.cli start --bootstrap --port 4001

# Research agent
python3 -m hyperspace.cli start --agent --research \
  --bootstrap-addr /ip4/.../p2p/... \
  --max-experiments 100 \
  --interval 5.0
```

| Option | Description |
|--------|-------------|
| `--bootstrap` | Run as bootstrap discovery node |
| `--agent --research` | Run as research agent |
| `--port INT` | Port to listen on (0 = random) |
| `--bootstrap-addr TEXT` | Bootstrap peer multiaddr |
| `--max-experiments INT` | Max experiments to run (default: 1000) |
| `--interval FLOAT` | Seconds between experiments (default: 5.0) |

## Protocol

Results are broadcast as JSON over GossipSub:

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

## Project Structure

```
hyperspace-clone/
├── src/hyperspace/
│   ├── __init__.py      # Package exports
│   ├── protocol.py      # Message types (ExperimentResult, etc.)
│   ├── hardware.py      # Hardware detection
│   ├── experiments.py   # Experiment runner (simulated)
│   ├── node.py          # libp2p + GossipSub node
│   ├── agent.py         # Autonomous research agent
│   └── cli.py           # Command line interface
├── tests/
│   ├── test_protocol.py
│   ├── test_hardware.py
│   ├── test_experiments.py
│   └── test_agent.py
├── pyproject.toml
├── setup.py
└── README.md
```

## Development

```bash
# Run tests
pytest tests/ -v

# Run specific test file
pytest tests/test_experiments.py -v
```

## Extending

### Real ML Experiments

Replace `ExperimentRunner._simulate_experiment()` with actual model training:

```python
def _simulate_experiment(self, config: ExperimentConfig) -> float:
    # Replace with real training
    model = create_model(config)
    score = train_and_evaluate(model, config)
    return score
```

### Custom Experiment Types

Add new experiment strategies in `experiments.py`:

```python
def suggest_next(self, history, strategy="bayesian"):
    if strategy == "bayesian":
        return self._bayesian_optimization(history)
    # ...
```

## License

MIT
