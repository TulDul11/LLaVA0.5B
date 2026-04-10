import warnings
warnings.filterwarnings("ignore")

import torch
import requests
import copy
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

# --- Config ---
pretrained = "lmms-lab/llava-onevision-qwen2-0.5b-ov"
model_name = "llava_qwen"

# Use "cuda" if you have a GPU, otherwise "cpu"
device = "cuda" if torch.cuda.is_available() else "cpu"
device_map = "auto" if device == "cuda" else "cpu"

print(f"Using device: {device}")

# --- Load model ---
tokenizer, model, image_processor, max_length = load_pretrained_model(
    pretrained, None, model_name, device_map=device_map,
    attn_implementation="eager"
)
model.eval()

# --- Load image (swap URL or path as needed) ---
url = "https://github.com/haotian-liu/LLaVA/blob/1a91fc274d7c35a9b50b3cb29c4247ae5837ce39/images/llava_v1_5_radar.jpg?raw=true"
image = Image.open(requests.get(url, stream=True).raw)

# --- Process image ---
image_tensor = process_images([image], image_processor, model.config)
image_tensor = [img.to(dtype=torch.float16 if device == "cuda" else torch.float32, device=device) for img in image_tensor]

# --- Build prompt ---
conv_template = "qwen_1_5"
question = DEFAULT_IMAGE_TOKEN + "\nWhat is shown in this image?"
conv = copy.deepcopy(conv_templates[conv_template])
conv.append_message(conv.roles[0], question)
conv.append_message(conv.roles[1], None)
prompt = conv.get_prompt()

input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)

# --- Generate ---
with torch.inference_mode():
    output = model.generate(
        input_ids,
        images=image_tensor,
        image_sizes=[image.size],
        do_sample=False,
        temperature=0,
        max_new_tokens=512,
    )

print(tokenizer.batch_decode(output, skip_special_tokens=True)[0])