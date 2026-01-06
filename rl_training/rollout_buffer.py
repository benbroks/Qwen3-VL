"""In-memory storage for trajectories.

Stores episodes and steps for REINFORCE training.
"""

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class Step:
    """Single step in an episode."""

    observation: bytes  # Screenshot PNG data
    action: dict  # Parsed action JSON
    log_prob: float  # Log probability of action
    reward: float = 0.0  # Assigned after episode ends


@dataclass
class Episode:
    """Complete episode trajectory."""

    steps: List[Step] = field(default_factory=list)
    success: bool = False
    task_id: str = ""

    def add_step(
        self,
        observation: bytes,
        action: dict,
        log_prob: float,
    ):
        """Add a step to the episode.

        Args:
            observation: Screenshot PNG data
            action: Parsed action dictionary
            log_prob: Log probability of the action
        """
        self.steps.append(
            Step(
                observation=observation,
                action=action,
                log_prob=log_prob,
            )
        )

    def assign_rewards(self, success: bool):
        """Assign rewards to all steps based on episode outcome.

        Args:
            success: Whether the episode was successful
        """
        self.success = success
        reward = 1.0 if success else -1.0

        for step in self.steps:
            step.reward = reward


class RolloutBuffer:
    """In-memory storage for episode trajectories."""

    def __init__(self):
        """Initialize empty buffer."""
        self.episodes: List[Episode] = []

    def add_episode(self, episode: Episode):
        """Add a completed episode to the buffer.

        Args:
            episode: Episode with assigned rewards
        """
        self.episodes.append(episode)

    def sample_batch(self, batch_size: int) -> List[Step]:
        """Sample a batch of steps from all episodes.

        Args:
            batch_size: Number of steps to sample

        Returns:
            List of sampled steps
        """
        # Collect all steps
        all_steps = []
        for episode in self.episodes:
            all_steps.extend(episode.steps)

        # Sample with replacement if needed
        if len(all_steps) <= batch_size:
            return all_steps

        return random.sample(all_steps, batch_size)

    def get_all_steps(self) -> List[Step]:
        """Get all steps from all episodes.

        Returns:
            List of all steps
        """
        all_steps = []
        for episode in self.episodes:
            all_steps.extend(episode.steps)
        return all_steps

    def clear(self):
        """Clear all episodes from buffer."""
        self.episodes = []

    def __len__(self) -> int:
        """Get number of episodes in buffer."""
        return len(self.episodes)

    @property
    def total_steps(self) -> int:
        """Get total number of steps across all episodes."""
        return sum(len(ep.steps) for ep in self.episodes)

    @property
    def success_rate(self) -> float:
        """Get fraction of successful episodes."""
        if not self.episodes:
            return 0.0
        return sum(1 for ep in self.episodes if ep.success) / len(self.episodes)

    @property
    def mean_episode_length(self) -> float:
        """Get average episode length."""
        if not self.episodes:
            return 0.0
        return sum(len(ep.steps) for ep in self.episodes) / len(self.episodes)

    @property
    def mean_reward(self) -> float:
        """Get average reward across all steps."""
        all_steps = self.get_all_steps()
        if not all_steps:
            return 0.0
        return sum(s.reward for s in all_steps) / len(all_steps)

    # Optional: Disk persistence for memory optimization

    def save_to_disk(self, path: str):
        """Save buffer to disk as JSON.

        Note: Screenshots are excluded to save space. This is mainly for
        debugging and logging purposes.

        Args:
            path: File path to save to
        """
        data = {
            "episodes": [
                {
                    "success": ep.success,
                    "task_id": ep.task_id,
                    "num_steps": len(ep.steps),
                    "steps": [
                        {
                            "action": step.action,
                            "log_prob": step.log_prob,
                            "reward": step.reward,
                        }
                        for step in ep.steps
                    ],
                }
                for ep in self.episodes
            ]
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_from_disk(self, path: str):
        """Load buffer from disk.

        Note: Screenshots are not restored. Use only for statistics/debugging.

        Args:
            path: File path to load from
        """
        with open(path) as f:
            data = json.load(f)

        self.episodes = []
        for ep_data in data["episodes"]:
            episode = Episode(
                success=ep_data["success"],
                task_id=ep_data["task_id"],
            )
            for step_data in ep_data["steps"]:
                episode.steps.append(
                    Step(
                        observation=b"",  # Screenshots not saved
                        action=step_data["action"],
                        log_prob=step_data["log_prob"],
                        reward=step_data["reward"],
                    )
                )
            self.episodes.append(episode)
