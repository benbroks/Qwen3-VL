# Qwen3-VL RL Training Pipeline Specification

## Overview

Build an on-policy reinforcement learning training harness for Qwen3-VL (8B) that enables the model to learn web browsing and navigation tasks through interaction with a browser environment. The system collects rollouts, computes rewards based on task success/failure, and trains the model using the REINFORCE algorithm.

**Reference material for REINFORCE**: See [Sutton & Barto Ch. 13](http://incompleteideas.net/book/RLbook2020.pdf), [Spinning Up Policy Gradient](https://spinningup.openai.com/en/latest/algorithms/vpg.html)

**Reference harness**: Port browser automation logic from [Qwen3-ComputerUse](https://github.com/benbroks/Qwen3-ComputerUse). This repo provides the Playwright integration, coordinate normalization, and action parsing that this RL pipeline builds upon.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        rl_training/                             │
├─────────────────────────────────────────────────────────────────┤
│  train.py          - Main training loop (rollout → train)       │
│  environment.py    - Browser env wrapper (Playwright)           │
│  agent.py          - Model inference, action parsing            │
│  rollout_buffer.py - In-memory storage for trajectories         │
│  verifier.py       - Task success/failure verification          │
│  config.py         - Hyperparameters, paths, flags              │
│  prompts.py        - System prompt (copied from ComputerUse)    │
└─────────────────────────────────────────────────────────────────┘
```

## Core Components

### 1. Environment (`environment.py`)

Browser environment using Playwright.

**Observations**:
- Screenshots resized to 1000x1000 normalized coordinate system
- Model outputs coordinates in 0-1000 range
- System denormalizes to actual screen dimensions at execution time

**Actions** (JSON format, matching existing harness):
```python
ActionType = Literal[
    "left_click", "double_click", "triple_click", "right_click",
    "type", "scroll", "key", "answer", "terminate"
]

Action = {
    "action": ActionType,
    "coordinate": [int, int],  # 0-1000 range, optional
    "text": str,               # for "type" action
    "key": str,                # for "key" action
}
```

**Configuration**:
- `--headless`: Run browser without GUI (default: False for debugging)
- `--num_envs`: Number of parallel browser instances (default: 2, max: 4)
- `--max_steps`: Hard step limit per episode (default: 50)

**Resolution flag** (SYSTEM-SPECIFIC):
```python
# Start at 1000x1000 to match existing harness
# Lower if performance is bottlenecked on constrained hardware
SCREENSHOT_RESOLUTION = (1000, 1000)  # Can reduce to (512, 512) or (256, 256)
```

### 2. Agent (`agent.py`)

Model wrapper for inference.

**Responsibilities**:
- Load Qwen3-VL model with appropriate dtype/device settings
- Process screenshots through the vision encoder
- Generate action JSON from model output
- Extract log-probabilities for REINFORCE

**SYSTEM-SPECIFIC settings for Apple Silicon**:
```python
model = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3-VL-8B",
    torch_dtype=torch.float16,  # NOT bfloat16 on MPS
    device_map="mps"
)

processor = AutoProcessor.from_pretrained(
    "Qwen/Qwen3-VL-8B",
    min_pixels=256*28*28,
    max_pixels=512*28*28  # Limit patches for speed
)
```

For NVIDIA GPUs, change to:
```python
torch_dtype=torch.bfloat16
device_map="auto"  # or "cuda"
# Remove min_pixels/max_pixels for full resolution
```

### 3. Rollout Buffer (`rollout_buffer.py`)

In-memory storage for trajectories.

```python
@dataclass
class Step:
    observation: torch.Tensor  # Screenshot tensor
    action: dict               # Parsed action JSON
    log_prob: float            # Log probability of action
    reward: float              # Assigned after episode ends

@dataclass
class Episode:
    steps: List[Step]
    success: bool
    task_id: str

class RolloutBuffer:
    episodes: List[Episode]

    def add_episode(self, episode: Episode) -> None
    def sample_batch(self, batch_size: int) -> List[Step]
    def clear(self) -> None
```

**Note**: If memory becomes a bottleneck, add JSON file persistence:
```python
def save_to_disk(self, path: str) -> None
def load_from_disk(self, path: str) -> None
```

### 4. Verifier (`verifier.py`)

Deterministic task success verification.

```python
class Verifier:
    def __init__(self, task_config: dict):
        self.target_url: Optional[str] = task_config.get("target_url")
        self.required_element: Optional[str] = task_config.get("element_selector")
        self.required_text: Optional[str] = task_config.get("page_text")

    def check_success(self, page: Page) -> bool:
        """Returns True if ANY specified condition is met."""
        if self.target_url and self.target_url in page.url:
            return True
        if self.required_element and page.query_selector(self.required_element):
            return True
        if self.required_text and self.required_text in page.content():
            return True
        return False
```

**Design decision**: Accept exploits. If the model finds an unintended way to satisfy the verifier within game rules, that's valid. Focus on generalization through diverse training tasks rather than constraining solutions.

### 5. Training Loop (`train.py`)

On-policy REINFORCE implementation.

```python
def train():
    # Initialize
    model = load_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    buffer = RolloutBuffer()
    envs = [BrowserEnvironment() for _ in range(NUM_ENVS)]

    for iteration in range(MAX_ITERATIONS):
        # Phase 1: Collect rollouts
        model.eval()
        for env in envs:
            episode = collect_episode(model, env)
            buffer.add_episode(episode)

        # Phase 2: Compute rewards
        for episode in buffer.episodes:
            reward = +1.0 if episode.success else -1.0
            for step in episode.steps:
                step.reward = reward  # Same reward for all steps

        # Phase 3: Train
        model.train()
        batch = buffer.sample_batch(BATCH_SIZE)
        loss = reinforce_loss(batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Phase 4: Log metrics
        log_metrics(iteration, buffer)

        # Phase 5: Checkpoint
        if iteration % CHECKPOINT_FREQ == 0:
            save_checkpoint(model, optimizer, iteration)

        buffer.clear()

def reinforce_loss(batch: List[Step]) -> torch.Tensor:
    """
    REINFORCE: L = -E[log(pi(a|s)) * R]

    For each step, we have:
    - log_prob: log(pi(a|s)) computed during rollout
    - reward: +1 or -1 assigned after episode ends
    """
    loss = 0.0
    for step in batch:
        loss -= step.log_prob * step.reward
    return loss / len(batch)
```

### 6. Configuration (`config.py`)

```python
@dataclass
class RLConfig:
    # Model
    model_name: str = "Qwen/Qwen3-VL-8B"
    torch_dtype: str = "float16"  # SYSTEM-SPECIFIC: "bfloat16" for NVIDIA
    device_map: str = "mps"       # SYSTEM-SPECIFIC: "auto" or "cuda" for NVIDIA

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
```

### 7. Prompts (`prompts.py`)

System prompt copied from [Qwen3-ComputerUse](https://github.com/benbroks/Qwen3-ComputerUse):

```python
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
"""
```

**Action schema** (used for structured output):
```python
ACTION_SCHEMA = {
    "oneOf": [
        # Coordinate-based actions
        {
            "type": "object",
            "properties": {
                "action": {"enum": ["left_click", "double_click", "triple_click", "right_click", "middle_click", "mouse_move", "left_click_drag"]},
                "coordinate": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}
            },
            "required": ["action", "coordinate"],
            "additionalProperties": False
        },
        # Type action
        {
            "type": "object",
            "properties": {
                "action": {"const": "type"},
                "text": {"type": "string"}
            },
            "required": ["action", "text"],
            "additionalProperties": False
        },
        # Key action
        {
            "type": "object",
            "properties": {
                "action": {"const": "key"},
                "keys": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["action", "keys"],
            "additionalProperties": False
        },
        # Scroll action
        {
            "type": "object",
            "properties": {
                "action": {"const": "scroll"},
                "pixels": {"type": "integer"}
            },
            "required": ["action", "pixels"],
            "additionalProperties": False
        },
        # Wait action
        {
            "type": "object",
            "properties": {
                "action": {"const": "wait"},
                "time": {"type": "number"}
            },
            "required": ["action", "time"],
            "additionalProperties": False
        },
        # Terminate action
        {
            "type": "object",
            "properties": {
                "action": {"const": "terminate"},
                "status": {"enum": ["success", "failure"]}
            },
            "required": ["action", "status"],
            "additionalProperties": False
        }
    ]
}
```

### 8. Logging & Metrics

Standard metrics logged every iteration:

| Metric | Description |
|--------|-------------|
| `loss` | REINFORCE loss value |
| `mean_reward` | Average reward across episodes |
| `win_rate` | Fraction of successful episodes |
| `mean_episode_length` | Average steps per episode |
| `episodes_collected` | Number of episodes this iteration |

Implementation: Use Python `logging` + optional TensorBoard/WandB integration.

### 9. Checkpointing

Required for long training runs.

```python
def save_checkpoint(model, optimizer, iteration, path):
    torch.save({
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)

def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration']
```

## MVP Benchmark: Navigate to Login

**Task**: Starting from projecteuler.net homepage, click the login/sign-in button.

**Setup**:
- Start URL: `https://projecteuler.net`
- Goal: Navigate to the login page
- Requires 1 click to reach goal (simple baseline task)

**Verification**:
```python
task_config = {
    "start_url": "https://projecteuler.net",
    "target_url": "/sign_in",  # Login page URL
}
```

**Baseline measurement**: Before training, run `scripts/baseline_eval.py` to measure zero-shot win rate. This establishes the pre-training performance to compare against.

**Success criteria**: Model achieves measurable improvement over baseline zero-shot win rate after training.

## Implementation Order

1. **Environment wrapper** - Port Playwright logic from [Qwen3-ComputerUse](https://github.com/benbroks/Qwen3-ComputerUse)
2. **Agent** - Model loading, inference, log-prob extraction
3. **Verifier** - Simple URL/element checks
4. **Baseline script** - `scripts/baseline_eval.py` to measure zero-shot win rate (run before training)
5. **Rollout buffer** - In-memory storage
6. **Training loop** - REINFORCE implementation
7. **Checkpointing** - Save/resume capability
8. **Logging** - Metrics tracking

## Upgrade Paths

### Memory Optimization (if needed)
- **LoRA/QLoRA**: Only train adapter layers, freeze base model. Add `peft` dependency.
- **Gradient checkpointing**: Already supported in existing trainer, enable via config flag.
- **CPU offloading**: Keep optimizer states in RAM, move to GPU as needed (DeepSpeed ZeRO-Offload).
- **Quantization**: Load model in 4-bit with `bitsandbytes`.

### Algorithm Upgrades
- **PPO**: Add value head, compute advantages, use clipped surrogate objective. More stable than REINFORCE.
- **GRPO**: Group Relative Policy Optimization - compare trajectories within batch, no critic needed.
- **Reward shaping**: Add intermediate rewards for progress signals (page loads, elements found).

### Scale Upgrades
- **Multi-GPU**: Use `accelerate` or DeepSpeed for distributed training.
- **Cloud training**: Move to Lambda/RunPod for more VRAM, keep inference on Mac.
- **Async rollouts**: Decouple rollout collection from training with separate processes.

### Task Generalization
- **Multi-task training**: Train on diverse task types (navigation, form fill, click target).
- **Curriculum learning**: Start with easy tasks, progressively increase difficulty.
- **Hindsight relabeling**: Relabel failed trajectories with achieved goals.

## Code Style

- Follow PEP8 conventions
- Use type hints throughout
- Docstrings for public functions
- Mark system-specific code with `# SYSTEM-SPECIFIC:` comments

## Dependencies

```
torch>=2.0
transformers>=4.40
playwright
psutil
peft  # optional, for LoRA
bitsandbytes  # optional, for quantization
tensorboard  # optional, for logging
```

## Resolved Questions

1. **Exact system prompt**: ✅ Documented in Section 7 (Prompts). Copied from [Qwen3-ComputerUse](https://github.com/benbroks/Qwen3-ComputerUse).

2. **Task suite design**: ✅ MVP task defined: Navigate from `projecteuler.net` to login page. Single-click task for initial baseline.

3. **Baseline comparison**: ✅ Implementation plan: Create `scripts/baseline_eval.py` to run N episodes with the untrained model and measure zero-shot success rate before any RL training begins.
