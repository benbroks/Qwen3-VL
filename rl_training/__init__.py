"""RL Training Pipeline for Qwen3-VL browser automation."""

# Core modules (no external deps beyond stdlib)
from .config import RLConfig, get_config
from .prompts import ACTION_SCHEMA, SYSTEM_PROMPT
from .rollout_buffer import Episode, RolloutBuffer, Step

# Modules with external dependencies - import lazily
def __getattr__(name):
    """Lazy import for modules with external dependencies."""
    if name == "Agent":
        from .agent import Agent
        return Agent
    elif name == "BrowserEnvironment":
        from .environment import BrowserEnvironment
        return BrowserEnvironment
    elif name == "EnvState":
        from .environment import EnvState
        return EnvState
    elif name == "Verifier":
        from .verifier import Verifier
        return Verifier
    elif name == "VerifierFn":
        from .verifier import VerifierFn
        return VerifierFn
    elif name == "create_verifier_for_task":
        from .verifier import create_verifier_for_task
        return create_verifier_for_task
    elif name == "register_task":
        from .verifier import register_task
        return register_task
    elif name in ("url_contains", "element_exists", "text_visible", "all_of", "any_of", "create_vlm_verifier", "create_score_extractor", "ScoreExtractorFn"):
        from . import verifier
        return getattr(verifier, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Core (always available)
    "RLConfig",
    "get_config",
    "ACTION_SCHEMA",
    "SYSTEM_PROMPT",
    "Episode",
    "RolloutBuffer",
    "Step",
    # Lazy loaded (require external deps)
    "Agent",
    "BrowserEnvironment",
    "EnvState",
    # Verifier and helpers
    "Verifier",
    "VerifierFn",
    "create_verifier_for_task",
    "register_task",
    "url_contains",
    "element_exists",
    "text_visible",
    "all_of",
    "any_of",
    "create_vlm_verifier",
    "create_score_extractor",
    "ScoreExtractorFn",
]
