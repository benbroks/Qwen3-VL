import time
import psutil
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

def get_memory_mb():
    process = psutil.Process()
    return process.memory_info().rss / 1024 / 1024

def get_gpu_memory_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    elif torch.backends.mps.is_available():
        # MPS doesn't have direct memory query, return -1
        return -1
    return 0

print(f"Initial RAM: {get_memory_mb():.1f} MB")
print(f"Initial GPU: {get_gpu_memory_mb():.1f} MB")
print()

# default: Load the model on the available device(s)
print("Loading model...")
t0 = time.time()
mem0 = get_memory_mb()
# SYSTEM-SPECIFIC: torch.float16 and device_map="mps" for Apple Silicon
# Change to torch.bfloat16 and device_map="auto" or "cuda" for NVIDIA GPUs
model = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3-VL-2B-Thinking", torch_dtype=torch.float16, device_map="mps"
)
print(f"  Model load time: {time.time() - t0:.2f}s")
print(f"  RAM after model: {get_memory_mb():.1f} MB (delta: {get_memory_mb() - mem0:.1f} MB)")
print(f"  GPU after model: {get_gpu_memory_mb():.1f} MB")
print(f"  Model device: {model.device}")
print(f"  Model dtype: {model.dtype}")
# Check device map
if hasattr(model, 'hf_device_map'):
    print(f"  Device map: {model.hf_device_map}")
print()

# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
# model = AutoModelForImageTextToText.from_pretrained(
#     "Qwen/Qwen3-VL-235B-A22B-Instruct",
#     dtype=torch.bfloat16,
#     attn_implementation="flash_attention_2",
#     device_map="auto",
# )

print("Loading processor...")
t0 = time.time()
# SYSTEM-SPECIFIC: Limited resolution for faster inference on constrained hardware
# Remove min_pixels/max_pixels for full resolution on high-VRAM systems
processor = AutoProcessor.from_pretrained(
    "Qwen/Qwen3-VL-2B-Thinking",
    min_pixels=256*28*28,
    max_pixels=512*28*28
)
print(f"  Processor load time: {time.time() - t0:.2f}s")
print()

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
            },
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

# Preparation for inference
print("Preparing inputs (includes image download)...")
t0 = time.time()
mem0 = get_memory_mb()
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)
inputs = inputs.to(model.device)
print(f"  Input prep time: {time.time() - t0:.2f}s")
print(f"  RAM after inputs: {get_memory_mb():.1f} MB (delta: {get_memory_mb() - mem0:.1f} MB)")
print(f"  Input keys: {list(inputs.keys())}")
print(f"  Input IDs shape: {inputs.input_ids.shape}")
if 'pixel_values' in inputs:
    print(f"  Pixel values shape: {inputs.pixel_values.shape}")
print()

# Inference: Generation of the output
print("Generating response...", flush=True)
t0 = time.time()
mem0 = get_memory_mb()
generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
gen_time = time.time() - t0
num_tokens = generated_ids.shape[1] - inputs.input_ids.shape[1]
print(f"  Generation time: {gen_time:.2f}s")
print(f"  Tokens generated: {num_tokens}")
print(f"  Tokens/sec: {num_tokens / gen_time:.2f}")
print(f"  RAM after generation: {get_memory_mb():.1f} MB (delta: {get_memory_mb() - mem0:.1f} MB)")
print(f"  GPU after generation: {get_gpu_memory_mb():.1f} MB")
print()

generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)
print("Output:")
print(output_text)
