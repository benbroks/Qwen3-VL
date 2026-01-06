"""Main REINFORCE training loop.

On-policy RL training for browser navigation tasks.
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

from .agent import Agent
from .config import RLConfig, get_config
from .environment import BrowserEnvironment
from .rollout_buffer import Episode, RolloutBuffer
from .verifier import Verifier


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def collect_episode(
    agent: Agent,
    env: BrowserEnvironment,
    verifier: Verifier,
    task: str,
    task_id: str,
) -> Episode:
    """Collect a single episode trajectory.

    Args:
        agent: Model agent
        env: Browser environment
        verifier: Task verifier
        task: Task description
        task_id: Task identifier

    Returns:
        Completed episode with rewards assigned
    """
    episode = Episode(task_id=task_id)
    agent.reset()

    state = env.reset()
    success = False

    while not env.done:
        # Generate action from current screenshot
        action, log_prob = agent.generate_action(
            screenshot_bytes=state.screenshot,
            task=task,
            return_log_prob=True,
        )

        # Store step (log_prob can be None if generation failed)
        episode.add_step(
            observation=state.screenshot,
            action=action,
            log_prob=log_prob if log_prob is not None else 0.0,
        )

        # Check for success before executing action
        if verifier.check_success(env.page):
            success = True
            break

        # Execute action
        state = env.step(action)

        # Check for success after action
        if verifier.check_success(env.page):
            success = True
            break

    # Assign rewards based on outcome
    episode.assign_rewards(success)

    return episode


def reinforce_loss(batch: list, agent: Agent) -> torch.Tensor:
    """Compute REINFORCE loss.

    REINFORCE: L = -E[log(pi(a|s)) * R]

    For each step, we have:
    - log_prob: log(pi(a|s)) computed during rollout
    - reward: +1 or -1 assigned after episode ends

    Args:
        batch: List of Step objects
        agent: Agent (for device placement)

    Returns:
        Scalar loss tensor
    """
    if not batch:
        return torch.tensor(0.0, requires_grad=True)

    # Compute loss as negative sum of log_prob * reward
    loss = torch.tensor(0.0, device=agent.device, requires_grad=True)

    for step in batch:
        # REINFORCE: maximize E[log_prob * reward]
        # Gradient descent minimizes, so we negate
        step_loss = -step.log_prob * step.reward
        loss = loss + step_loss

    return loss / len(batch)


def save_checkpoint(
    agent: Agent,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    config: RLConfig,
):
    """Save training checkpoint.

    Args:
        agent: Model agent
        optimizer: Optimizer
        iteration: Current iteration
        config: Configuration
    """
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    path = checkpoint_dir / f"checkpoint_{iteration:06d}.pt"

    torch.save(
        {
            "iteration": iteration,
            "model_state_dict": agent.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )

    logger.info(f"Saved checkpoint to {path}")


def load_checkpoint(
    path: str,
    agent: Agent,
    optimizer: torch.optim.Optimizer,
) -> int:
    """Load training checkpoint.

    Args:
        path: Checkpoint file path
        agent: Model agent
        optimizer: Optimizer

    Returns:
        Iteration number from checkpoint
    """
    checkpoint = torch.load(path)
    agent.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    logger.info(f"Loaded checkpoint from {path}")
    return checkpoint["iteration"]


def log_metrics(
    iteration: int,
    buffer: RolloutBuffer,
    loss: float,
    log_dir: str,
):
    """Log training metrics.

    Args:
        iteration: Current iteration
        buffer: Rollout buffer with episode data
        loss: Current loss value
        log_dir: Directory for logs
    """
    metrics = {
        "iteration": iteration,
        "loss": loss,
        "mean_reward": buffer.mean_reward,
        "win_rate": buffer.success_rate,
        "mean_episode_length": buffer.mean_episode_length,
        "episodes_collected": len(buffer),
        "total_steps": buffer.total_steps,
    }

    logger.info(
        f"Iter {iteration}: "
        f"loss={loss:.4f}, "
        f"win_rate={metrics['win_rate']:.2%}, "
        f"mean_reward={metrics['mean_reward']:.2f}, "
        f"ep_len={metrics['mean_episode_length']:.1f}, "
        f"episodes={metrics['episodes_collected']}"
    )

    # Save metrics to file
    log_path = Path(log_dir) / "metrics.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    import json
    with open(log_path, "a") as f:
        f.write(json.dumps(metrics) + "\n")


def train(config: Optional[RLConfig] = None, resume_from: Optional[str] = None):
    """Main training loop.

    Args:
        config: Training configuration (uses default if None)
        resume_from: Path to checkpoint to resume from
    """
    if config is None:
        config = get_config()

    logger.info(f"Starting training with config: {config}")

    # Initialize components
    logger.info("Loading model...")
    agent = Agent(config)

    optimizer = torch.optim.AdamW(
        agent.parameters(),
        lr=config.learning_rate,
    )

    buffer = RolloutBuffer()
    verifier = Verifier(config.task_config)

    # Task description for the MVP
    task = "Navigate to the login/sign-in page."
    task_id = "projecteuler_login"

    # Resume from checkpoint if specified
    start_iteration = 0
    if resume_from:
        start_iteration = load_checkpoint(resume_from, agent, optimizer)
        start_iteration += 1  # Start from next iteration

    # Create environments
    logger.info(f"Creating {config.num_envs} browser environments...")
    envs = []
    for i in range(config.num_envs):
        env = BrowserEnvironment(config)
        env.__enter__()
        envs.append(env)

    try:
        for iteration in range(start_iteration, config.max_iterations):
            # Phase 1: Collect rollouts
            logger.info(f"Iteration {iteration}: Collecting rollouts...")
            agent.eval()

            for env in envs:
                episode = collect_episode(
                    agent=agent,
                    env=env,
                    verifier=verifier,
                    task=task,
                    task_id=task_id,
                )
                buffer.add_episode(episode)

            # Phase 2: Train
            logger.info(f"Iteration {iteration}: Training...")
            agent.train()

            batch = buffer.sample_batch(config.batch_size)
            loss = reinforce_loss(batch, agent)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_value = loss.item()

            # Phase 3: Log metrics
            log_metrics(iteration, buffer, loss_value, config.log_dir)

            # Phase 4: Checkpoint
            if iteration > 0 and iteration % config.checkpoint_freq == 0:
                save_checkpoint(agent, optimizer, iteration, config)

            # Clear buffer for next iteration (on-policy)
            buffer.clear()

    finally:
        # Clean up environments
        logger.info("Cleaning up environments...")
        for env in envs:
            env.__exit__(None, None, None)

    # Save final checkpoint
    save_checkpoint(agent, optimizer, config.max_iterations, config)
    logger.info("Training complete!")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train Qwen3-VL on browser tasks")

    parser.add_argument(
        "--resume",
        type=str,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=2,
        help="Number of parallel browser environments",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=1000,
        help="Maximum training iterations",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browser in headless mode",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
        help="Learning rate",
    )

    args = parser.parse_args()

    config = get_config()
    config.num_envs = args.num_envs
    config.max_iterations = args.max_iterations
    config.headless = args.headless
    config.learning_rate = args.learning_rate

    train(config=config, resume_from=args.resume)


if __name__ == "__main__":
    main()
