"""Task success/failure verification.

Deterministic verification of task completion based on URL, element presence, or page content.

Design decision: Accept exploits. If the model finds an unintended way to satisfy
the verifier within game rules, that's valid. Focus on generalization through
diverse training tasks rather than constraining solutions.
"""

import json
from typing import TYPE_CHECKING, Callable, Optional

from playwright.sync_api import Page

if TYPE_CHECKING:
    from .agent import Agent

# Type alias for custom verifier functions
VerifierFn = Callable[[Page], bool]


class Verifier:
    """Deterministic task success verifier.

    Supports two modes:
    1. Config-based: Check URL, element selector, or page text
    2. Custom function: Provide a callable that takes Page and returns bool

    For config-based, checks if ANY specified condition is met:
    - target_url: URL contains this string
    - element_selector: CSS selector exists on page
    - page_text: Text exists in page content
    """

    def __init__(
        self,
        task_config: Optional[dict] = None,
        custom_fn: Optional[VerifierFn] = None,
    ):
        """Initialize verifier with task configuration or custom function.

        Args:
            task_config: Dictionary with optional keys:
                - target_url: URL substring to match
                - element_selector: CSS selector to find
                - page_text: Text to search for
            custom_fn: Custom verification function (Page) -> bool.
                      If provided, takes precedence over task_config.
        """
        self.custom_fn = custom_fn

        task_config = task_config or {}
        self.target_url: Optional[str] = task_config.get("target_url")
        self.required_element: Optional[str] = task_config.get("element_selector")
        self.required_text: Optional[str] = task_config.get("page_text")

    def check_success(self, page: Page) -> bool:
        """Check if task is successfully completed.

        If custom_fn is provided, uses that exclusively.
        Otherwise, returns True if ANY specified condition is met.

        Args:
            page: Playwright Page object

        Returns:
            True if task is complete, False otherwise
        """
        # Custom function takes precedence
        if self.custom_fn is not None:
            try:
                return self.custom_fn(page)
            except Exception:
                return False

        # Check URL match
        if self.target_url and self.target_url in page.url:
            return True

        # Check element presence
        if self.required_element:
            try:
                if page.query_selector(self.required_element):
                    return True
            except Exception:
                pass

        # Check page text
        if self.required_text:
            try:
                if self.required_text in page.content():
                    return True
            except Exception:
                pass

        return False


def url_contains(substring: str) -> VerifierFn:
    """Create a verifier function that checks if URL contains a substring."""
    def verify(page: Page) -> bool:
        return substring in page.url
    return verify


def element_exists(selector: str) -> VerifierFn:
    """Create a verifier function that checks if an element exists."""
    def verify(page: Page) -> bool:
        return page.query_selector(selector) is not None
    return verify


def text_visible(text: str) -> VerifierFn:
    """Create a verifier function that checks if text is visible on page."""
    def verify(page: Page) -> bool:
        return text in page.content()
    return verify


def all_of(*verifiers: VerifierFn) -> VerifierFn:
    """Combine verifiers with AND logic - all must pass."""
    def verify(page: Page) -> bool:
        return all(v(page) for v in verifiers)
    return verify


def any_of(*verifiers: VerifierFn) -> VerifierFn:
    """Combine verifiers with OR logic - any must pass."""
    def verify(page: Page) -> bool:
        return any(v(page) for v in verifiers)
    return verify


def create_vlm_verifier(agent: "Agent", prompt: str, debug: bool = False) -> VerifierFn:
    """Create a verifier that uses a VLM to check task completion.

    The agent analyzes the current screenshot and returns a JSON response
    indicating whether the task is complete.

    Args:
        agent: Agent instance (should be separate from the solving agent)
        prompt: Prompt instructing the model what to check for.
               Should request JSON output with a "solved" boolean field.
        debug: If True, print verifier responses for debugging.

    Returns:
        Verifier function that returns True if model outputs {"solved": true}
    """
    def verify(page: Page) -> bool:
        # Capture current screenshot
        screenshot_bytes = page.screenshot(type="png")

        # Reset agent to avoid conversation history pollution
        agent.reset()

        # Ask the model to verify task completion
        action, _ = agent.generate_action(
            screenshot_bytes=screenshot_bytes,
            task=prompt,
            return_log_prob=False,
        )

        # Parse response - look for {"solved": true/false} in description or raw output
        response = action.get("description", "")

        if debug:
            print(f"[VLM Verifier] Response: {response[:500]}")

        # Try to find JSON in response
        try:
            start_idx = response.find("{")
            end_idx = response.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                result = json.loads(json_str)
                return result.get("solved", False) is True
        except (json.JSONDecodeError, AttributeError):
            pass

        # Fallback: check for True/true in response
        response_lower = response.lower()
        if '"solved": true' in response_lower or '"solved":true' in response_lower:
            return True

        return False

    return verify


# Type alias for score extractor functions
ScoreExtractorFn = Callable[[Page], int]


def create_score_extractor(agent: "Agent", prompt: str, debug: bool = False) -> ScoreExtractorFn:
    """Create a score extractor that uses a VLM to read the score from the page.

    The agent analyzes the current screenshot and returns a JSON response
    with the extracted score.

    Args:
        agent: Agent instance (should be separate from the solving agent)
        prompt: Prompt instructing the model to extract the score.
               Should request JSON output with a "score" integer field.
        debug: If True, print extractor responses for debugging.

    Returns:
        Function that extracts score from page, returns 0 if extraction fails
    """
    def extract_score(page: Page) -> int:
        # Capture current screenshot
        screenshot_bytes = page.screenshot(type="png")

        # Reset agent to avoid conversation history pollution
        agent.reset()

        # Ask the model to extract the score
        action, _ = agent.generate_action(
            screenshot_bytes=screenshot_bytes,
            task=prompt,
            return_log_prob=False,
        )

        # Parse response - look for {"score": <number>} in description
        response = action.get("description", "")

        if debug:
            print(f"[Score Extractor] Response: {response[:500]}")

        # Try to find JSON in response
        try:
            start_idx = response.find("{")
            end_idx = response.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                result = json.loads(json_str)
                score = result.get("score", 0)
                if isinstance(score, (int, float)):
                    return int(score)
        except (json.JSONDecodeError, AttributeError, ValueError):
            pass

        # Fallback: try to find a number associated with "score"
        import re
        # Try various patterns
        patterns = [
            r'"?score"?\s*[:\s]\s*(\d+)',  # "score": 123 or score: 123
            r'score\s+(?:is|starts?\s+at|of)\s+(\d+)',  # score is 0, score starts at 0
            r'(\d+)\s+(?:is\s+the\s+)?score',  # 0 is the score
        ]
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return int(match.group(1))

        return 0

    return extract_score


# Task registry: maps task names to (config, custom_fn) tuples
# Either config or custom_fn can be None
TASK_REGISTRY: dict[str, tuple[Optional[dict], Optional[VerifierFn]]] = {
    # MVP task: Navigate from projecteuler.net to login page
    "projecteuler_login": (
        {"target_url": "/sign_in"},
        None,
    ),
    # Additional tasks can be added here for curriculum learning
    "google_search": (
        {"target_url": "google.com/search"},
        None,
    ),
    # Example: Custom verifier using combinators
    "google_search_with_results": (
        None,
        all_of(
            url_contains("google.com/search"),
            element_exists("#search"),
        ),
    ),
}


def register_task(
    task_name: str,
    task_config: Optional[dict] = None,
    custom_fn: Optional[VerifierFn] = None,
) -> None:
    """Register a new task with its verifier configuration.

    Args:
        task_name: Unique name for the task
        task_config: Config-based verification (target_url, element_selector, page_text)
        custom_fn: Custom verification function (Page) -> bool
    """
    TASK_REGISTRY[task_name] = (task_config, custom_fn)


def create_verifier_for_task(task_name: str) -> Verifier:
    """Create a verifier for a predefined task.

    Args:
        task_name: Name of the predefined task

    Returns:
        Configured Verifier instance

    Raises:
        KeyError: If task_name is not registered
    """
    if task_name not in TASK_REGISTRY:
        raise KeyError(
            f"Unknown task: {task_name}. "
            f"Available tasks: {list(TASK_REGISTRY.keys())}. "
            f"Use register_task() to add new tasks."
        )

    task_config, custom_fn = TASK_REGISTRY[task_name]
    return Verifier(task_config=task_config, custom_fn=custom_fn)
