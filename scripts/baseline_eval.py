#!/usr/bin/env python3
"""Baseline evaluation script.

Measures zero-shot win rate of the untrained model on various tasks.
Run this BEFORE training to establish baseline performance.

Usage:
    python scripts/baseline_eval.py --task projecteuler_login --num-episodes 10
    python scripts/baseline_eval.py --task websudoku --num-episodes 5
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from rl_training import (
    Agent,
    BrowserEnvironment,
    Episode,
    RLConfig,
    Verifier,
    create_vlm_verifier,
    create_score_extractor,
    get_config,
)
from rl_training.prompts import GAME_2048_VERIFIER_PROMPT, GAME_2048_TASK_PROMPT


# Task configurations
TASK_CONFIGS = {
    "projecteuler_login": {
        "start_url": "https://projecteuler.net",
        "target_url": "/sign_in",
        "description": "Navigate to the login/sign-in page.",
        "vlm_verifier": False,
        "scoring_task": False,
    },
    "game_2048": {
        "start_url": "https://play2048.co",
        "description": GAME_2048_TASK_PROMPT,
        "scoring_task": True,  # Extract score at end, success = score > threshold
        "score_prompt": GAME_2048_VERIFIER_PROMPT,
        "success_threshold": 4,  # Score must exceed this to count as success
    },
}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_episode(
    agent: Agent,
    env: BrowserEnvironment,
    verifier: Verifier,
    task: str,
    episode_num: int,
    scoring_task: bool = False,
) -> tuple[bool, int, list[dict]]:
    """Run a single evaluation episode.

    Args:
        agent: Model agent
        env: Browser environment
        verifier: Task verifier
        task: Task description
        episode_num: Episode number for logging
        scoring_task: If True, run for max_steps without checking success

    Returns:
        Tuple of (success, num_steps, action_history)
    """
    agent.reset()
    state = env.reset()
    action_history = []
    success = False

    logger.info(f"Episode {episode_num}: Starting from {env.start_url}")

    while not env.done:
        # Generate action
        action, _ = agent.generate_action(
            screenshot_bytes=state.screenshot,
            task=task,
            return_log_prob=False,  # Don't need log probs for evaluation
            stream=False,  # Set True to debug model thinking
        )

        action_history.append(action)
        logger.info(f"  Step {env.step_count}: {action}")

        # For scoring tasks, just run until max_steps (no success check)
        if scoring_task:
            # Execute action
            state = env.step(action)
            # Only stop on game over indication, not terminate action
            if action.get("action") == "terminate" and action.get("status") == "failure":
                logger.info(f"  Agent indicated game over")
                break
            continue

        # Check for success before action
        if verifier.check_success(env.page):
            success = True
            logger.info(f"  SUCCESS! Reached goal.")
            break

        # Execute action
        state = env.step(action)

        # Check for success after action
        if verifier.check_success(env.page):
            success = True
            logger.info(f"  SUCCESS! Reached goal at {env.page.url}")
            break

        # Check for terminate action
        if action.get("action") == "terminate":
            logger.info(f"  Agent terminated with status: {action.get('status')}")
            break

    if not success and not scoring_task:
        logger.info(f"  FAILED after {env.step_count} steps. Final URL: {env.page.url}")

    return success, env.step_count, action_history


def evaluate(
    config: RLConfig,
    num_episodes: int,
    task_name: str = "projecteuler_login",
    save_results: bool = True,
) -> dict:
    """Run baseline evaluation.

    Args:
        config: RL configuration
        num_episodes: Number of episodes to run
        task_name: Name of task to evaluate (must be in TASK_CONFIGS)
        save_results: Whether to save results to file

    Returns:
        Dictionary with evaluation results
    """
    if task_name not in TASK_CONFIGS:
        raise ValueError(f"Unknown task: {task_name}. Available: {list(TASK_CONFIGS.keys())}")

    task_config = TASK_CONFIGS[task_name]
    is_scoring_task = task_config.get("scoring_task", False)

    logger.info(f"Starting baseline evaluation with {num_episodes} episodes")
    logger.info(f"Task: {task_name}")
    logger.info(f"Start URL: {task_config['start_url']}")
    if is_scoring_task:
        threshold = task_config.get("success_threshold", 0)
        logger.info(f"Scoring task: Run {config.max_steps_per_episode} steps, success = score > {threshold}")

    # Update config with task-specific settings
    config.task_config = {
        "start_url": task_config["start_url"],
        "target_url": task_config.get("target_url", ""),
    }

    # Initialize solving agent
    logger.info("Loading solving agent...")
    agent = Agent(config)
    agent.eval()

    # Initialize verifier and/or score extractor
    verifier = Verifier(task_config={})  # Dummy verifier for scoring tasks
    score_extractor = None

    if is_scoring_task:
        logger.info("Loading score extractor agent (separate instance)...")
        extractor_agent = Agent(config)
        extractor_agent.eval()
        score_extractor = create_score_extractor(
            extractor_agent, task_config["score_prompt"], debug=True
        )
        logger.info("Using VLM-based score extractor")
    elif task_config.get("vlm_verifier"):
        logger.info("Loading verifier agent (separate instance for VLM verification)...")
        verifier_agent = Agent(config)
        verifier_agent.eval()
        verifier = Verifier(
            custom_fn=create_vlm_verifier(verifier_agent, task_config["vlm_prompt"], debug=True)
        )
        logger.info("Using VLM-based verifier")
    else:
        verifier = Verifier(config.task_config)
        logger.info("Using config-based verifier")

    task = task_config["description"]

    results = {
        "timestamp": datetime.now().isoformat(),
        "task_name": task_name,
        "num_episodes": num_episodes,
        "config": {
            "model_name": config.model_name,
            "start_url": task_config["start_url"],
            "max_steps": config.max_steps_per_episode,
            "scoring_task": is_scoring_task,
        },
        "episodes": [],
    }

    successes = 0
    total_steps = 0
    scores = []

    with BrowserEnvironment(config) as env:
        for i in range(num_episodes):
            success, steps, actions = run_episode(
                agent=agent,
                env=env,
                verifier=verifier,
                task=task,
                episode_num=i + 1,
                scoring_task=is_scoring_task,
            )

            episode_result = {
                "episode": i + 1,
                "steps": steps,
                "actions": actions,
            }

            if is_scoring_task:
                # Extract score at end of episode using VLM
                score = score_extractor(env.page)
                episode_result["score"] = score
                scores.append(score)
                # Success = score exceeds threshold
                threshold = task_config.get("success_threshold", 0)
                success = score > threshold
                episode_result["success"] = success
                logger.info(f"  Episode {i + 1} score: {score} (success: {success})")
            else:
                episode_result["success"] = success

            if success:
                successes += 1
            results["episodes"].append(episode_result)
            total_steps += steps

    # Compute summary statistics
    win_rate = successes / num_episodes
    mean_steps = total_steps / num_episodes

    results["summary"] = {
        "win_rate": win_rate,
        "successes": successes,
        "failures": num_episodes - successes,
        "mean_steps": mean_steps,
    }

    if is_scoring_task and scores:
        results["summary"]["mean_score"] = sum(scores) / len(scores)
        results["summary"]["max_score"] = max(scores)
        results["summary"]["min_score"] = min(scores)
        results["summary"]["all_scores"] = scores

    logger.info("=" * 50)
    logger.info("BASELINE EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"Episodes: {num_episodes}")
    logger.info(f"Successes: {successes}")
    logger.info(f"Failures: {num_episodes - successes}")
    logger.info(f"Win Rate: {win_rate:.1%}")
    logger.info(f"Mean Steps: {mean_steps:.1f}")
    if is_scoring_task and scores:
        logger.info(f"Mean Score: {sum(scores)/len(scores):.1f}")
        logger.info(f"Scores: {scores}")
    logger.info("=" * 50)

    # Save results
    if save_results:
        results_dir = Path("logs/baseline")
        results_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = results_dir / f"{task_name}_{timestamp}.json"

        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(f"Results saved to {results_path}")

    return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate zero-shot performance on browser tasks"
    )

    parser.add_argument(
        "--task",
        type=str,
        default="projecteuler_login",
        choices=list(TASK_CONFIGS.keys()),
        help="Task to evaluate",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum steps per episode",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browser in headless mode",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to file",
    )

    args = parser.parse_args()

    config = get_config()
    config.max_steps_per_episode = args.max_steps
    config.headless = args.headless

    evaluate(
        config=config,
        num_episodes=args.num_episodes,
        task_name=args.task,
        save_results=not args.no_save,
    )


if __name__ == "__main__":
    main()
