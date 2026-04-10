"""
LLaVA OneVision — Image Benchmark
Measures inference time and saves output to a .txt file.
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import copy
import time
import os
import sys
import argparse
from datetime import datetime
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

DEFAULT_PROMPT = "Describe this image in detail."
PRETRAINED = "lmms-lab/llava-onevision-qwen2-0.5b-ov"
MODEL_NAME = "llava_qwen"
CONV_TEMPLATE = "qwen_1_5"


def parse_args():
    parser = argparse.ArgumentParser(description="LLaVA OneVision Image Benchmark")
    parser.add_argument("image", help="Path to the image file")
    parser.add_argument(
        "--prompt",
        default=None,
        help=f'Custom prompt (default: "{DEFAULT_PROMPT}")'
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max new tokens to generate (default: 512)"
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to save result .txt files (default: results/)"
    )
    return parser.parse_args()


def get_device_info():
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return device, gpu_name, total_vram
    return "cpu", "CPU", 0.0


def load_model(device, device_map):
    print("Loading model...")
    t0 = time.time()
    tokenizer, model, image_processor, max_length = load_pretrained_model(
        PRETRAINED, None, MODEL_NAME,
        device_map=device_map,
        attn_implementation="eager"
    )
    model.eval()
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s")
    return tokenizer, model, image_processor, load_time


def run_benchmark(image_path, prompt, tokenizer, model, image_processor, device, max_tokens):
    image = Image.open(image_path).convert("RGB")

    image_tensor = process_images([image], image_processor, model.config)
    dtype = torch.float16 if device == "cuda" else torch.float32
    image_tensor = [img.to(dtype=dtype, device=device) for img in image_tensor]

    question = DEFAULT_IMAGE_TOKEN + "\n" + prompt
    conv = copy.deepcopy(conv_templates[CONV_TEMPLATE])
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt_text = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.time()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image.size],
            do_sample=False,
            temperature=0,
            max_new_tokens=max_tokens,
        )
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    num_tokens = output_ids.shape[-1] - input_ids.shape[-1]
    tokens_per_sec = num_tokens / elapsed if elapsed > 0 else 0

    vram_used = 0.0
    if device == "cuda":
        vram_used = torch.cuda.max_memory_allocated() / 1024**3

    return output_text, elapsed, num_tokens, tokens_per_sec, vram_used


def save_results(output_dir, image_path, prompt, output_text, elapsed,
                 num_tokens, tokens_per_sec, vram_used, total_vram,
                 gpu_name, device, load_time):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_stem = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(output_dir, f"image_{image_stem}_{timestamp}.txt")

    lines = [
        "=" * 60,
        "LLaVA OneVision — Image Benchmark Results",
        "=" * 60,
        f"Timestamp      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Image          : {image_path}",
        f"Prompt         : {prompt}",
        "-" * 60,
        "Hardware",
        f"  Device       : {device.upper()}",
        f"  GPU          : {gpu_name}" if device == "cuda" else "  GPU          : N/A",
        f"  VRAM used    : {vram_used:.2f} GB / {total_vram:.2f} GB" if device == "cuda" else "  VRAM         : N/A",
        "-" * 60,
        "Performance",
        f"  Model load   : {load_time:.2f}s",
        f"  Inference    : {elapsed:.2f}s",
        f"  Tokens out   : {num_tokens}",
        f"  Tokens/sec   : {tokens_per_sec:.1f}",
        "-" * 60,
        "Output",
        "",
        output_text,
        "",
        "=" * 60,
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return out_path


def main():
    args = parse_args()

    if not os.path.isfile(args.image):
        print(f"Error: Image not found: {args.image}")
        sys.exit(1)

    prompt = args.prompt if args.prompt else DEFAULT_PROMPT

    device, gpu_name, total_vram = get_device_info()
    device_map = "auto" if device == "cuda" else "cpu"

    print(f"Device         : {device.upper()}")
    if device == "cuda":
        print(f"GPU            : {gpu_name}")
        print(f"VRAM           : {total_vram:.1f} GB")
    print(f"Image          : {args.image}")
    print(f"Prompt         : {prompt}")
    print()

    tokenizer, model, image_processor, load_time = load_model(device, device_map)

    print("Running inference...")
    output_text, elapsed, num_tokens, tokens_per_sec, vram_used = run_benchmark(
        args.image, prompt, tokenizer, model, image_processor, device, args.max_tokens
    )

    print()
    print("-" * 40)
    print(f"Inference time : {elapsed:.2f}s")
    print(f"Tokens out     : {num_tokens}")
    print(f"Tokens/sec     : {tokens_per_sec:.1f}")
    if device == "cuda":
        print(f"VRAM used      : {vram_used:.2f} GB / {total_vram:.2f} GB")
    print("-" * 40)
    print("Output:")
    print(output_text)
    print("-" * 40)

    out_path = save_results(
        args.output_dir, args.image, prompt, output_text,
        elapsed, num_tokens, tokens_per_sec, vram_used,
        total_vram, gpu_name, device, load_time
    )
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
