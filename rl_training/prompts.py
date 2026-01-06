"""System prompt and action schema for the RL agent.

Copied from Qwen3-ComputerUse reference implementation.
"""

# Verifier prompt for 2048 score extraction
GAME_2048_VERIFIER_PROMPT = """Look at the SCORE number shown at the top of the 2048 game.

Output ONLY this JSON with the score number you see: {"score": 0}

Replace 0 with the actual score shown. If score is not visible, use 0."""

# Task-specific system prompt addition for 2048
GAME_2048_TASK_PROMPT = """Play 2048 using ONLY arrow keys. DO NOT CLICK - clicks do nothing in this game.

Every action MUST be one of these four:
{"action": "key", "keys": ["ArrowUp"], "description": "Move up"}
{"action": "key", "keys": ["ArrowDown"], "description": "Move down"}
{"action": "key", "keys": ["ArrowLeft"], "description": "Move left"}
{"action": "key", "keys": ["ArrowRight"], "description": "Move right"}

Combine matching tiles to score points."""

SYSTEM_PROMPT = """You are a GUI automation assistant. Use mouse and keyboard to interact with a browser.

* This is an interface to a browser GUI. You control it by outputting JSON actions.
* The screen's resolution is 1000x1000. All coordinates use this grid.
* Whenever you intend to click on an element, consult the screenshot to determine the coordinates.
* If clicking failed to activate an element, try adjusting your cursor position so the tip visually falls on the element.
* Make sure to click buttons, links, icons, etc with the cursor tip in the CENTER of the element. Don't click on edges.
* Some actions may take time to complete, so you may need to wait and observe the results.

Available actions:

* `left_click`: Click the left mouse button at a specified (x, y) coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) coordinate (selects entire line/paragraph).
* `right_click`: Click the right mouse button at a specified (x, y) coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) coordinate on the screen.
* `mouse_move`: Move the cursor to a specified (x, y) coordinate without clicking.
* `left_click_drag`: Click and drag the cursor from current position to a specified (x, y) coordinate.
* `type`: Type a string of text on the keyboard. The current field will be cleared first.
* `key`: Performs key down presses on the keys passed in order, then releases in reverse order. Use for shortcuts like ["Control", "c"] or single keys like ["Enter"].
* `scroll`: Scroll the mouse wheel. Positive values scroll up, negative values scroll down.
* `wait`: Wait for specified number of seconds for the page to load or update.
* `terminate`: End the task and report completion status as "success" or "failure".

Response format:

Always respond with a JSON object containing:
1. "action": The action type (one of the above)
2. Action-specific parameters (coordinate, text, keys, etc.)
3. "description": Two sentences - first describing the key characteristics of the current page/screen, second explaining what the action is intended to accomplish.

Example response:
{"action": "left_click", "coordinate": [500, 120], "description": "The page shows a website homepage with a navigation bar containing Sign In and Register links at the top right. Clicking the Sign In link will navigate to the login page."}
"""

ACTION_SCHEMA = {
    "oneOf": [
        # Coordinate-based actions
        {
            "type": "object",
            "properties": {
                "action": {
                    "enum": [
                        "left_click",
                        "double_click",
                        "triple_click",
                        "right_click",
                        "middle_click",
                        "mouse_move",
                        "left_click_drag",
                    ]
                },
                "coordinate": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "description": {
                    "type": "string",
                    "description": "Two sentences: page characteristics and intended action impact",
                },
            },
            "required": ["action", "coordinate", "description"],
            "additionalProperties": False,
        },
        # Type action
        {
            "type": "object",
            "properties": {
                "action": {"const": "type"},
                "text": {"type": "string"},
                "description": {
                    "type": "string",
                    "description": "Two sentences: page characteristics and intended action impact",
                },
            },
            "required": ["action", "text", "description"],
            "additionalProperties": False,
        },
        # Key action
        {
            "type": "object",
            "properties": {
                "action": {"const": "key"},
                "keys": {"type": "array", "items": {"type": "string"}},
                "description": {
                    "type": "string",
                    "description": "Two sentences: page characteristics and intended action impact",
                },
            },
            "required": ["action", "keys", "description"],
            "additionalProperties": False,
        },
        # Scroll action
        {
            "type": "object",
            "properties": {
                "action": {"const": "scroll"},
                "pixels": {"type": "integer"},
                "description": {
                    "type": "string",
                    "description": "Two sentences: page characteristics and intended action impact",
                },
            },
            "required": ["action", "pixels", "description"],
            "additionalProperties": False,
        },
        # Wait action
        {
            "type": "object",
            "properties": {
                "action": {"const": "wait"},
                "time": {"type": "number"},
                "description": {
                    "type": "string",
                    "description": "Two sentences: page characteristics and intended action impact",
                },
            },
            "required": ["action", "time", "description"],
            "additionalProperties": False,
        },
        # Terminate action
        {
            "type": "object",
            "properties": {
                "action": {"const": "terminate"},
                "status": {"enum": ["success", "failure"]},
                "description": {
                    "type": "string",
                    "description": "Two sentences: page characteristics and reason for termination",
                },
            },
            "required": ["action", "status", "description"],
            "additionalProperties": False,
        },
    ]
}
