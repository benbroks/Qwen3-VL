"""Model wrapper for inference and action generation.

Handles model loading, screenshot processing, action generation, and log-probability extraction.
"""

import base64
import json
import re
import sys
import threading
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, TextIteratorStreamer

from .config import RLConfig
from .prompts import SYSTEM_PROMPT


class Agent:
    """Agent wrapper for Qwen3-VL model inference.

    Responsibilities:
    - Load Qwen3-VL model with appropriate dtype/device settings
    - Process screenshots through the vision encoder
    - Generate action JSON from model output
    - Extract log-probabilities for REINFORCE
    """

    def __init__(self, config: RLConfig):
        """Initialize agent with model and processor.

        Args:
            config: RL configuration
        """
        self.config = config

        # Load model
        # SYSTEM-SPECIFIC: torch.float16 for Apple Silicon, torch.bfloat16 for NVIDIA
        dtype = self._get_dtype()
        print(f"Loading model {config.model_name}...")
        self.model = AutoModelForImageTextToText.from_pretrained(
            config.model_name,
            dtype=dtype,  # Using dtype per CLAUDE.md
            device_map=config.device_map,
        )
        print(f"  Model device: {self.model.device}")
        print(f"  Model dtype: {self.model.dtype}")

        # Load processor with pixel limits for speed
        # SYSTEM-SPECIFIC: Limit patches for speed on constrained hardware
        print("Loading processor...")
        self.processor = AutoProcessor.from_pretrained(
            config.model_name,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
        )

        # Conversation history for context
        self._conversation_history: List[dict] = []
        self._context_window = 5  # Keep last N turns

    def _get_dtype(self) -> torch.dtype:
        """Get appropriate dtype based on config."""
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        return dtype_map.get(self.config.dtype, torch.float16)

    def reset(self):
        """Reset conversation history for new episode."""
        self._conversation_history = []

    def _prepare_messages(
        self, screenshot_bytes: bytes, task: str
    ) -> List[dict]:
        """Prepare messages for model input.

        Args:
            screenshot_bytes: PNG screenshot data
            task: Task description

        Returns:
            List of message dictionaries
        """
        # Convert screenshot to base64 data URI
        image_b64 = base64.b64encode(screenshot_bytes).decode("utf-8")

        messages = []

        # Add system prompt with action format instructions
        messages.append({
            "role": "system",
            "content": [
                {"type": "text", "text": SYSTEM_PROMPT},
            ],
        })

        # Add conversation history (limited by context window)
        recent_history = self._conversation_history[-self._context_window * 2:]
        messages.extend(recent_history)

        # Build current user message with screenshot
        # Include task in first message, otherwise just ask for next action
        if not self._conversation_history:
            prompt_text = f"Task: {task}\n\nWhat action should I take? Respond with a JSON action."
        else:
            prompt_text = "What action should I take next? Respond with a JSON action."

        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": f"data:image/png;base64,{image_b64}",
                },
                {
                    "type": "text",
                    "text": prompt_text,
                },
            ],
        })

        return messages

    def generate_action(
        self,
        screenshot_bytes: bytes,
        task: str,
        return_log_prob: bool = True,
        stream: bool = False,
    ) -> Tuple[dict, Optional[float]]:
        """Generate an action from the current screenshot.

        Args:
            screenshot_bytes: PNG screenshot data
            task: Task description
            return_log_prob: Whether to compute and return log probability
            stream: Whether to stream output tokens to stdout for debugging

        Returns:
            Tuple of (action_dict, log_probability)
        """
        messages = self._prepare_messages(screenshot_bytes, task)

        # Prepare inputs using apply_chat_template (matching demo.py approach)
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        # Generate with log probabilities
        # Note: Thinking models need many tokens for reasoning + action output
        with torch.no_grad():
            if stream and not return_log_prob:
                # Use streaming for debugging
                streamer = TextIteratorStreamer(
                    self.processor.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                )
                generation_kwargs = dict(
                    **inputs,
                    max_new_tokens=2048,
                    do_sample=False,
                    repetition_penalty=1.2,  # Prevent repetitive loops
                    streamer=streamer,
                )
                # Run generation in a thread
                thread = threading.Thread(target=self.model.generate, kwargs=generation_kwargs)
                thread.start()

                # Stream output
                response_text = ""
                print("[Agent thinking] ", end="", flush=True)
                for text in streamer:
                    print(text, end="", flush=True)
                    response_text += text
                print()  # Newline after streaming
                thread.join()
                generated_ids = None  # Not available with streaming
            elif return_log_prob:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    do_sample=True,
                    temperature=0.7,
                    repetition_penalty=1.2,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                generated_ids = outputs.sequences
                # Trim and decode
                generated_ids_trimmed = [
                    out_ids[len(in_ids):]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                response_text = self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
            else:
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    do_sample=False,
                    repetition_penalty=1.2,
                )
                # Trim and decode
                generated_ids_trimmed = [
                    out_ids[len(in_ids):]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                response_text = self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]

        # Parse action from response
        action = self._parse_action(response_text)

        # Compute log probability (only available in return_log_prob mode)
        log_prob = None
        if return_log_prob:
            log_prob = self._compute_log_prob(outputs.scores, generated_ids_trimmed[0])

        # Update conversation history (content must be list format for processor)
        # Include action taken and description for context in future steps
        description = action.get("description", "No description provided.")
        action_summary = self._format_action_summary(action, description)

        self._conversation_history.append({
            "role": "user",
            "content": [
                {"type": "text", "text": "[Screenshot]"},
            ],
        })
        self._conversation_history.append({
            "role": "assistant",
            "content": [
                {"type": "text", "text": action_summary},
            ],
        })

        return action, log_prob

    def _format_action_summary(self, action: dict, description: str) -> str:
        """Format action and description for conversation history.

        Args:
            action: Parsed action dictionary
            description: Action description from model

        Returns:
            Formatted summary string
        """
        action_type = action.get("action", "unknown")

        # Build action details based on type
        if "coordinate" in action:
            coord = action["coordinate"]
            action_detail = f'{action_type} at ({coord[0]}, {coord[1]})'
        elif action_type == "type":
            action_detail = f'type "{action.get("text", "")}"'
        elif action_type == "key":
            action_detail = f'key {action.get("keys", [])}'
        elif action_type == "scroll":
            action_detail = f'scroll {action.get("pixels", 0)} pixels'
        elif action_type == "wait":
            action_detail = f'wait {action.get("time", 0)} seconds'
        elif action_type == "terminate":
            action_detail = f'terminate with status: {action.get("status", "unknown")}'
        else:
            action_detail = action_type

        return f"Action: {action_detail}\nDescription: {description}"

    def _parse_action(self, response_text: str) -> dict:
        """Parse action JSON from model response.

        Args:
            response_text: Raw model output

        Returns:
            Parsed action dictionary
        """
        # Try to find JSON in the response
        try:
            # Look for JSON object - find opening brace and match to closing
            start_idx = response_text.find("{")
            if start_idx != -1:
                # Find matching closing brace (handle nested structures)
                depth = 0
                for i, char in enumerate(response_text[start_idx:], start_idx):
                    if char == "{":
                        depth += 1
                    elif char == "}":
                        depth -= 1
                        if depth == 0:
                            json_str = response_text[start_idx : i + 1]
                            action = json.loads(json_str)
                            if "action" in action:
                                # Normalize arrow key shortcuts
                                action = self._normalize_action(action)
                                return action
                            break
        except json.JSONDecodeError:
            pass

        # Fallback: terminate with failure (include description)
        return {
            "action": "terminate",
            "status": "failure",
            "description": f"Failed to parse action from model response. Raw output: {response_text[:200]}",
        }

    def _normalize_action(self, action: dict) -> dict:
        """Normalize non-standard action formats to valid actions.

        Handles common model mistakes like "right_arrow" -> {"action": "key", "keys": ["ArrowRight"]}
        """
        action_type = action.get("action", "")

        # Map arrow shorthand to proper key action
        arrow_mapping = {
            "right_arrow": "ArrowRight",
            "left_arrow": "ArrowLeft",
            "up_arrow": "ArrowUp",
            "down_arrow": "ArrowDown",
            "arrow_right": "ArrowRight",
            "arrow_left": "ArrowLeft",
            "arrow_up": "ArrowUp",
            "arrow_down": "ArrowDown",
        }

        if action_type.lower() in arrow_mapping:
            return {
                "action": "key",
                "keys": [arrow_mapping[action_type.lower()]],
                "description": action.get("description", "Arrow key press"),
            }

        # Normalize "click" to "left_click"
        if action_type.lower() == "click":
            action["action"] = "left_click"

        return action

    def _compute_log_prob(
        self, scores: Tuple[torch.Tensor, ...], generated_ids: torch.Tensor
    ) -> float:
        """Compute log probability of the generated sequence.

        Args:
            scores: Tuple of logit tensors for each generation step
            generated_ids: Generated token IDs

        Returns:
            Sum of log probabilities
        """
        log_prob_sum = 0.0

        for step_idx, (score, token_id) in enumerate(
            zip(scores, generated_ids.tolist())
        ):
            # Get log softmax of scores
            log_probs = torch.log_softmax(score[0], dim=-1)
            log_prob_sum += log_probs[token_id].item()

        return log_prob_sum

    def train(self):
        """Set model to training mode."""
        self.model.train()

    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()

    def parameters(self):
        """Get model parameters for optimizer."""
        return self.model.parameters()

    def state_dict(self):
        """Get model state dict for checkpointing."""
        return self.model.state_dict()

    def load_state_dict(self, state_dict):
        """Load model state dict from checkpoint."""
        self.model.load_state_dict(state_dict)
