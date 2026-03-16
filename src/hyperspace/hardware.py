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
