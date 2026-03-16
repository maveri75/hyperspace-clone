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
