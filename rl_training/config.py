"""Configuration for RL training pipeline."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class RLConfig:
    """Hyperparameters and settings for RL training.

    SYSTEM-SPECIFIC: Default settings are configured for Apple Silicon (MPS).
    For NVIDIA GPUs, change dtype to "bfloat16" and device_map to "auto" or "cuda".
    """

    # Model
    model_name: str = "Qwen/Qwen3-VL-2B-Thinking"
    dtype: str = "float16"  # SYSTEM-SPECIFIC: "bfloat16" for NVIDIA
    device_map: str = "mps"  # SYSTEM-SPECIFIC: "auto" or "cuda" for NVIDIA

    # Processor settings (SYSTEM-SPECIFIC: limit patches for speed on constrained hardware)
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28

    # Environment
    num_envs: int = 2
    max_steps_per_episode: int = 50
    screenshot_resolution: Tuple[int, int] = (1000, 1000)
    headless: bool = False

    # Training
    learning_rate: float = 1e-5
    batch_size: int = 32
    max_iterations: int = 1000
    checkpoint_freq: int = 50

    # Paths
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"

    # Task configuration (MVP: navigate to login)
    task_config: dict = field(default_factory=lambda: {
        "start_url": "https://projecteuler.net",
        "target_url": "/sign_in",
    })


def get_config() -> RLConfig:
    """Get default configuration."""
    return RLConfig()
