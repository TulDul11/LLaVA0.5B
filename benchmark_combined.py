"""
LLaVA OneVision — Combined Benchmark
Runs image + video tests, reports GPU info, VRAM usage, and tokens/sec.
Saves a full summary .txt report.
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import copy
import time
import os
import sys
import argparse
import platform
from datetime import datetime
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

IMAGE_PROMPT = "Describe this image in detail."
VIDEO_PROMPT = "Describe what is happening in this video."
PRETRAINED = "lmms-lab/llava-onevision-qwen2-0.5b-ov"
MODEL_NAME = "llava_qwen"
CONV_TEMPLATE = "qwen_1_5"


def parse_args():
    parser = argparse.ArgumentParser(description="LLaVA OneVision Combined Benchmark")
    parser.add_argument("--image", default=None, help="Path to a test image")
    parser.add_argument("--video", default=None, help="Path to a test video")
    parser.add_argument("--frames", type=int, default=8, help="Frames to sample from video (default: 8)")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max new tokens per test (default: 256)")
    parser.add_argument("--output-dir", default="results", help="Directory for output files (default: results/)")
    return parser.parse_args()


def get_device_info():
    info = {
        "platform": platform.system(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "gpu_name": "N/A",
        "total_vram_gb": 0.0,
        "cuda_version": "N/A",
    }
    if torch.cuda.is_available():
        info["device"] = "cuda"
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["total_vram_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
        info["cuda_version"] = torch.version.cuda or "N/A"
    return info


def load_model(device, device_map):
    print("Loading model...")
    t0 = time.time()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        PRETRAINED, None, MODEL_NAME,
        device_map=device_map,
        attn_implementation="eager"
    )
    model.eval()
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s\n")
    return tokenizer, model, image_processor, load_time


def build_prompt_ids(question, tokenizer, device):
    conv = copy.deepcopy(conv_templates[CONV_TEMPLATE])
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt_text = conv.get_prompt()
    return tokenizer_image_token(
        prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)


def run_image_test(image_path, tokenizer, model, image_processor, device, max_tokens):
    print(f"[Image] Running: {image_path}")
    image = Image.open(image_path).convert("RGB")
    dtype = torch.float16 if device == "cuda" else torch.float32

    image_tensor = process_images([image], image_processor, model.config)
    image_tensor = [img.to(dtype=dtype, device=device) for img in image_tensor]

    input_ids = build_prompt_ids(DEFAULT_IMAGE_TOKEN + "\n" + IMAGE_PROMPT, tokenizer, device)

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
    vram_used = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0

    result = {
        "status": "ok",
        "path": image_path,
        "elapsed": elapsed,
        "num_tokens": num_tokens,
        "tokens_per_sec": num_tokens / elapsed if elapsed > 0 else 0,
        "vram_used_gb": vram_used,
        "output": output_text,
    }
    print(f"  Done — {elapsed:.2f}s | {result['tokens_per_sec']:.1f} tok/s | VRAM: {vram_used:.2f} GB")
    return result


def run_video_test(video_path, num_frames, tokenizer, model, image_processor, device, max_tokens):
    print(f"[Video] Running: {video_path} ({num_frames} frames)")
    try:
        import av
    except ImportError:
        print("  Skipped — PyAV not installed. Run: pip install av")
        return {"status": "skipped", "reason": "PyAV not installed"}

    frames = []
    image_sizes = []
    video_info = {}

    try:
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            total = stream.frames or 0
            video_info = {
                "resolution": f"{stream.width}x{stream.height}",
                "fps": float(stream.average_rate) if stream.average_rate else 0,
                "duration": f"{float(stream.duration * stream.time_base):.1f}s" if stream.duration else "unknown",
                "total_frames": total,
            }
            indices = set(
                int(i * max(total - 1, 1) / max(num_frames - 1, 1))
                for i in range(num_frames)
            ) if total > 0 else set(range(num_frames))

            for i, frame in enumerate(container.decode(video=0)):
                if i in indices:
                    pil = frame.to_image()
                    frames.append(pil)
                    image_sizes.append(pil.size)
                if len(frames) >= num_frames:
                    break
    except Exception as e:
        print(f"  Error reading video: {e}")
        return {"status": "error", "reason": str(e)}

    dtype = torch.float16 if device == "cuda" else torch.float32
    image_tensors = [
        process_images([f], image_processor, model.config)[0].to(dtype=dtype, device=device)
        for f in frames
    ]

    frame_tokens = " ".join([DEFAULT_IMAGE_TOKEN] * len(frames))
    input_ids = build_prompt_ids(frame_tokens + "\n" + VIDEO_PROMPT, tokenizer, device)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.time()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensors,
            image_sizes=image_sizes,
            do_sample=False,
            temperature=0,
            max_new_tokens=max_tokens,
        )
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    num_tokens = output_ids.shape[-1] - input_ids.shape[-1]
    vram_used = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0

    result = {
        "status": "ok",
        "path": video_path,
        "elapsed": elapsed,
        "num_tokens": num_tokens,
        "tokens_per_sec": num_tokens / elapsed if elapsed > 0 else 0,
        "vram_used_gb": vram_used,
        "output": output_text,
        "video_info": video_info,
        "frames_sampled": len(frames),
    }
    print(f"  Done — {elapsed:.2f}s | {result['tokens_per_sec']:.1f} tok/s | VRAM: {vram_used:.2f} GB")
    return result


def save_report(output_dir, dev_info, load_time, image_result, video_result):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"combined_benchmark_{timestamp}.txt")

    def section(title):
        return ["-" * 60, title, "-" * 60]

    lines = [
        "=" * 60,
        "LLaVA OneVision — Combined Benchmark Report",
        "=" * 60,
        f"Timestamp      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model          : {PRETRAINED}",
        "",
    ]

    lines += section("System Info")
    lines += [
        f"  OS           : {dev_info['platform']}",
        f"  Python       : {dev_info['python']}",
        f"  PyTorch      : {dev_info['torch']}",
        f"  Device       : {dev_info['device'].upper()}",
        f"  GPU          : {dev_info['gpu_name']}",
        f"  CUDA         : {dev_info['cuda_version']}",
        f"  VRAM total   : {dev_info['total_vram_gb']:.2f} GB",
        f"  Model load   : {load_time:.2f}s",
        "",
    ]

    lines += section("Image Test")
    if image_result is None:
        lines.append("  Not run (no --image provided)")
    elif image_result["status"] != "ok":
        lines.append(f"  Status: {image_result['status']} — {image_result.get('reason','')}")
    else:
        lines += [
            f"  File         : {image_result['path']}",
            f"  Prompt       : {IMAGE_PROMPT}",
            f"  Inference    : {image_result['elapsed']:.2f}s",
            f"  Tokens out   : {image_result['num_tokens']}",
            f"  Tokens/sec   : {image_result['tokens_per_sec']:.1f}",
            f"  VRAM used    : {image_result['vram_used_gb']:.2f} GB",
            "",
            "  Output:",
            f"  {image_result['output']}",
        ]
    lines.append("")

    lines += section("Video Test")
    if video_result is None:
        lines.append("  Not run (no --video provided)")
    elif video_result["status"] != "ok":
        lines.append(f"  Status: {video_result['status']} — {video_result.get('reason','')}")
    else:
        vi = video_result.get("video_info", {})
        lines += [
            f"  File         : {video_result['path']}",
            f"  Prompt       : {VIDEO_PROMPT}",
            f"  Resolution   : {vi.get('resolution','?')}",
            f"  FPS          : {vi.get('fps', 0):.1f}",
            f"  Duration     : {vi.get('duration','?')}",
            f"  Frames used  : {video_result['frames_sampled']}",
            f"  Inference    : {video_result['elapsed']:.2f}s",
            f"  Tokens out   : {video_result['num_tokens']}",
            f"  Tokens/sec   : {video_result['tokens_per_sec']:.1f}",
            f"  VRAM used    : {video_result['vram_used_gb']:.2f} GB",
            "",
            "  Output:",
            f"  {video_result['output']}",
        ]
    lines.append("")

    lines += section("Summary")
    results_ran = []
    if image_result and image_result["status"] == "ok":
        results_ran.append(("Image", image_result))
    if video_result and video_result["status"] == "ok":
        results_ran.append(("Video", video_result))

    if results_ran:
        for label, r in results_ran:
            lines.append(f"  {label:10} — {r['elapsed']:.2f}s inference | {r['tokens_per_sec']:.1f} tok/s | {r['vram_used_gb']:.2f} GB VRAM")
        avg_tps = sum(r["tokens_per_sec"] for _, r in results_ran) / len(results_ran)
        max_vram = max(r["vram_used_gb"] for _, r in results_ran)
        lines += [
            "",
            f"  Avg tok/sec  : {avg_tps:.1f}",
            f"  Peak VRAM    : {max_vram:.2f} GB / {dev_info['total_vram_gb']:.2f} GB",
        ]
    else:
        lines.append("  No tests completed.")

    lines += ["", "=" * 60]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return out_path


def main():
    args = parse_args()

    if not args.image and not args.video:
        print("Error: provide at least --image or --video (or both).")
        print("  Example: python benchmark_combined.py --image photo.jpg --video clip.mp4")
        sys.exit(1)

    dev_info = get_device_info()
    device = dev_info["device"]
    device_map = "auto" if device == "cuda" else "cpu"

    print("=" * 50)
    print("LLaVA OneVision — Combined Benchmark")
    print("=" * 50)
    print(f"Device         : {device.upper()}")
    print(f"GPU            : {dev_info['gpu_name']}")
    print(f"VRAM           : {dev_info['total_vram_gb']:.1f} GB")
    print(f"CUDA           : {dev_info['cuda_version']}")
    print(f"PyTorch        : {dev_info['torch']}")
    print()

    tokenizer, model, image_processor, load_time = load_model(device, device_map)

    image_result = None
    video_result = None

    if args.image:
        if not os.path.isfile(args.image):
            print(f"[Image] File not found: {args.image} — skipping")
            image_result = {"status": "error", "reason": "file not found"}
        else:
            image_result = run_image_test(
                args.image, tokenizer, model, image_processor, device, args.max_tokens
            )

    if args.video:
        if not os.path.isfile(args.video):
            print(f"[Video] File not found: {args.video} — skipping")
            video_result = {"status": "error", "reason": "file not found"}
        else:
            video_result = run_video_test(
                args.video, args.frames, tokenizer, model, image_processor, device, args.max_tokens
            )

    out_path = save_report(args.output_dir, dev_info, load_time, image_result, video_result)

    print()
    print("=" * 50)
    print("Summary")
    print("=" * 50)
    for label, result in [("Image", image_result), ("Video", video_result)]:
        if result and result["status"] == "ok":
            print(f"  {label:8} — {result['elapsed']:.2f}s | {result['tokens_per_sec']:.1f} tok/s | {result['vram_used_gb']:.2f} GB VRAM")
        elif result:
            print(f"  {label:8} — {result['status']}")
        else:
            print(f"  {label:8} — not run")
    print(f"\nReport saved to: {out_path}")


if __name__ == "__main__":
    main()
