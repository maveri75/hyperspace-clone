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
