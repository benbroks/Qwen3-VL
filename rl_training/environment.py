"""Browser environment wrapper using Playwright.

Ported from Qwen3-ComputerUse reference implementation.
"""

import io
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from PIL import Image
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

from .config import RLConfig


@dataclass
class EnvState:
    """Environment state after each action."""

    screenshot: bytes  # PNG-formatted image data
    url: str  # Current webpage address


# Key mapping from common names to Playwright format
KEY_MAPPING = {
    "return": "Enter",
    "enter": "Enter",
    "ctrl": "Control",
    "control": "Control",
    "cmd": "Meta",
    "command": "Meta",
    "meta": "Meta",
    "alt": "Alt",
    "option": "Alt",
    "shift": "Shift",
    "tab": "Tab",
    "escape": "Escape",
    "esc": "Escape",
    "backspace": "Backspace",
    "delete": "Delete",
    "space": " ",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "home": "Home",
    "end": "End",
}


class BrowserEnvironment:
    """Browser environment for RL training using Playwright.

    Observations:
    - Screenshots resized to normalized coordinate system (default 1000x1000)
    - Model outputs coordinates in 0-1000 range
    - System denormalizes to actual screen dimensions at execution time
    """

    def __init__(
        self,
        config: RLConfig,
        start_url: Optional[str] = None,
    ):
        """Initialize browser environment.

        Args:
            config: RL configuration
            start_url: Initial URL (overrides config if provided)
        """
        self.config = config
        self.start_url = start_url or config.task_config.get(
            "start_url", "https://projecteuler.net"
        )
        self.resolution = config.screenshot_resolution
        self.headless = config.headless

        # Playwright objects (initialized in __enter__)
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None

        # State tracking
        self._step_count = 0
        self._done = False

    def __enter__(self) -> "BrowserEnvironment":
        """Start browser and navigate to start URL."""
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=self.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-web-security",
                "--disable-features=IsolateOrigins,site-per-process",
            ],
        )
        self._context = self._browser.new_context(
            viewport={"width": self.resolution[0], "height": self.resolution[1]},
            device_scale_factor=1,
        )

        self._page = self._context.new_page()

        # Redirect new tabs to current page (single-tab enforcement)
        # Register AFTER creating initial page to avoid closing it
        self._context.on("page", self._handle_new_page)

        self._page.goto(self.start_url, wait_until="domcontentloaded")
        self._wait_for_load()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Clean up browser resources."""
        if self._context:
            self._context.close()
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    def _handle_new_page(self, page: Page):
        """Redirect new tabs back to main page."""
        url = page.url
        page.close()
        if url and url != "about:blank":
            self._page.goto(url, wait_until="domcontentloaded")

    def _wait_for_load(self, timeout: float = 5.0):
        """Wait for page to finish loading."""
        try:
            self._page.wait_for_load_state("networkidle", timeout=timeout * 1000)
        except Exception:
            # Timeout is acceptable; page may have continuous network activity
            pass

    def _normalize_key(self, key: str) -> str:
        """Normalize key name to Playwright format."""
        return KEY_MAPPING.get(key.lower(), key)

    def _denormalize_coordinate(self, coord: Tuple[int, int]) -> Tuple[int, int]:
        """Convert from 1000x1000 grid to actual screen dimensions.

        For now, we use 1000x1000 viewport, so no conversion needed.
        This method exists for future flexibility if viewport differs from coordinate system.
        """
        # Since viewport matches coordinate system, return as-is
        return coord

    def reset(self) -> EnvState:
        """Reset environment to initial state.

        Returns:
            Initial environment state
        """
        self._page.goto(self.start_url, wait_until="domcontentloaded")
        self._wait_for_load()
        self._step_count = 0
        self._done = False
        return self.current_state()

    def current_state(self) -> EnvState:
        """Get current screenshot and URL.

        Returns:
            Current environment state
        """
        screenshot = self._page.screenshot(type="png")
        return EnvState(screenshot=screenshot, url=self._page.url)

    def screen_size(self) -> Tuple[int, int]:
        """Get viewport dimensions."""
        return self.resolution

    @property
    def page(self) -> Page:
        """Get underlying Playwright page for verifier access."""
        return self._page

    @property
    def done(self) -> bool:
        """Check if episode is done."""
        return self._done

    @property
    def step_count(self) -> int:
        """Get current step count."""
        return self._step_count

    def step(self, action: dict) -> EnvState:
        """Execute an action and return new state.

        Args:
            action: Action dictionary with "action" key and action-specific params

        Returns:
            New environment state after action
        """
        if self._done:
            return self.current_state()

        self._step_count += 1
        action_type = action.get("action")

        # Check for termination or max steps
        if action_type == "terminate":
            self._done = True
            return self.current_state()

        if self._step_count >= self.config.max_steps_per_episode:
            self._done = True
            return self.current_state()

        # Execute action
        try:
            if action_type in [
                "left_click",
                "double_click",
                "triple_click",
                "right_click",
                "middle_click",
            ]:
                coord = action.get("coordinate", [500, 500])
                x, y = self._denormalize_coordinate(tuple(coord))
                self._execute_click(action_type, x, y)

            elif action_type == "mouse_move":
                coord = action.get("coordinate", [500, 500])
                x, y = self._denormalize_coordinate(tuple(coord))
                self._page.mouse.move(x, y)

            elif action_type == "left_click_drag":
                coord = action.get("coordinate", [500, 500])
                x, y = self._denormalize_coordinate(tuple(coord))
                self._page.mouse.down()
                self._page.mouse.move(x, y)
                self._page.mouse.up()

            elif action_type == "type":
                text = action.get("text", "")
                # Clear existing content first
                self._page.keyboard.press("Control+a")
                self._page.keyboard.type(text)

            elif action_type == "key":
                keys = action.get("keys", [])
                self._execute_key_combination(keys)

            elif action_type == "scroll":
                pixels = action.get("pixels", 0)
                # Playwright scroll: positive delta scrolls down
                # Spec: positive values scroll up, negative scroll down
                self._page.mouse.wheel(0, -pixels)

            elif action_type == "wait":
                wait_time = action.get("time", 1.0)
                time.sleep(min(wait_time, 5.0))  # Cap wait time

        except Exception as e:
            # Log error but continue - browser may have navigated
            print(f"Action execution error: {e}")

        self._wait_for_load(timeout=2.0)
        return self.current_state()

    def _execute_click(self, click_type: str, x: int, y: int):
        """Execute a click action."""
        if click_type == "left_click":
            self._page.mouse.click(x, y)
        elif click_type == "double_click":
            self._page.mouse.dblclick(x, y)
        elif click_type == "triple_click":
            self._page.mouse.click(x, y, click_count=3)
        elif click_type == "right_click":
            self._page.mouse.click(x, y, button="right")
        elif click_type == "middle_click":
            self._page.mouse.click(x, y, button="middle")

    def _execute_key_combination(self, keys: list):
        """Execute a key combination."""
        if not keys:
            return

        normalized_keys = [self._normalize_key(k) for k in keys]

        if len(normalized_keys) == 1:
            self._page.keyboard.press(normalized_keys[0])
        else:
            # Press modifier keys, type last key, release modifiers
            modifiers = normalized_keys[:-1]
            final_key = normalized_keys[-1]

            for mod in modifiers:
                self._page.keyboard.down(mod)

            self._page.keyboard.press(final_key)

            for mod in reversed(modifiers):
                self._page.keyboard.up(mod)


def resize_screenshot(screenshot_bytes: bytes, target_size: Tuple[int, int]) -> bytes:
    """Resize screenshot to target dimensions.

    Args:
        screenshot_bytes: PNG image data
        target_size: Target (width, height)

    Returns:
        Resized PNG image data
    """
    image = Image.open(io.BytesIO(screenshot_bytes))
    if image.size != target_size:
        image = image.resize(target_size, Image.Resampling.LANCZOS)

    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
