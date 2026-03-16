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
