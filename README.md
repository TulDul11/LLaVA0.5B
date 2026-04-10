# LLaVA OneVision (0.5B) — Windows Setup Guide

Running `lmms-lab/llava-onevision-qwen2-0.5b-ov` locally on Windows.

---

## Requirements

### Hardware
- **RAM:** 8 GB minimum (16 GB recommended)
- **GPU:** NVIDIA GPU with 4 GB+ VRAM (optional but strongly recommended — CPU works, just slow)
- **Disk:** ~6 GB free (model + dependencies)

### Software to Install First

| Software | Version | Link |
|---|---|---|
| Python | 3.10.11 | https://www.python.org/downloads/release/python-31011/ |
| Git | Latest | https://git-scm.com/download/win |
| CUDA Toolkit | 12.1 | https://developer.nvidia.com/cuda-12-1-0-download-archive |
| cuDNN | 9.x for CUDA 12 | https://developer.nvidia.com/cudnn |

> **Python install tip:** During setup, check ✅ **"Add Python to PATH"**  
> **CUDA install tip:** Choose your actual Windows version (10 or 11). Ignore Server options. Use **Express** install.  
> To find your Windows version: press `Win + R`, type `winver`, hit Enter.

---

## CUDA & cuDNN Setup

### Verify CUDA installed correctly
```bat
nvcc --version
nvidia-smi
```
`nvcc` should show `release 12.1`. `nvidia-smi` should show **CUDA Version: 12.1** in the top-right.

If `nvcc` is not recognized, add these to your system PATH manually:
```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\libnvvp
```
*(Win + S → "Environment Variables" → System variables → Path → Edit → New)*

### Install cuDNN
The cuDNN installer places files in:
```
C:\Program Files\NVIDIA\CUDNN\v9.x.x\
```

Add these folders to your system PATH (same steps as above, replace version number with what was installed):
```
C:\Program Files\NVIDIA\CUDNN\v9.x.x\bin
C:\Program Files\NVIDIA\CUDNN\v9.x.x\include
C:\Program Files\NVIDIA\CUDNN\v9.x.x\lib
```

Verify cuDNN is installed by checking this file exists:
```
C:\Program Files\NVIDIA\CUDNN\v9.x.x\include\cudnn.h
```

---

## Project Setup

### 1. Create a virtual environment with Python 3.10

First check your installed Python versions:
```bat
py -0
```

Create the venv pinned to 3.10:
```bat
py -3.10 -m venv llava-env
```

### 2. Activate the venv

```bat
llava-env\Scripts\activate
```

You should see `(llava-env)` at the start of your prompt. **Always activate before running anything.**

Verify the correct Python is being used:
```bat
python --version
```
Should print `Python 3.10.x`.

### 3. Install PyTorch (with CUDA 12.1)

**With NVIDIA GPU:**
```bat
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
```

**CPU only:**
```bat
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install LLaVA-NeXT and dependencies

```bat
pip install git+https://github.com/LLaVA-VL/LLaVA-NeXT.git
pip install pillow==10.3.0 requests==2.31.0 accelerate==0.30.1 transformers==4.40.2
pip install "numpy<2"
pip install einops
```

---

## Running the Model

Create `run_llava.py` in your project folder:

```python
import warnings
warnings.filterwarnings("ignore")

import torch
import copy
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

# --- Config ---
pretrained = "lmms-lab/llava-onevision-qwen2-0.5b-ov"
model_name = "llava_qwen"
device = "cuda" if torch.cuda.is_available() else "cpu"
device_map = "auto" if device == "cuda" else "cpu"

print(f"Using device: {device}")

# --- Load model ---
tokenizer, model, image_processor, max_length = load_pretrained_model(
    pretrained, None, model_name, device_map=device_map,
    attn_implementation="eager"
)
model.eval()

# --- Load image (place your image in the same folder as this script) ---
url = "https://github.com/haotian-liu/LLaVA/blob/1a91fc274d7c35a9b50b3cb29c4247ae5837ce39/images/llava_v1_5_radar.jpg?raw=true"
image = Image.open(requests.get(url, stream=True).raw)

# --- Process image ---
image_tensor = process_images([image], image_processor, model.config)
image_tensor = [
    img.to(dtype=torch.float16 if device == "cuda" else torch.float32, device=device)
    for img in image_tensor
]

# --- Build prompt ---
conv_template = "qwen_1_5"
question = DEFAULT_IMAGE_TOKEN + "\nWhat is shown in this image?"
conv = copy.deepcopy(conv_templates[conv_template])
conv.append_message(conv.roles[0], question)
conv.append_message(conv.roles[1], None)
prompt = conv.get_prompt()

input_ids = tokenizer_image_token(
    prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
).unsqueeze(0).to(device)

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
```

Then run it:
```bat
python run_llava.py
```

> **First run:** The model (~2 GB) will download automatically from Hugging Face and cache at  
> `C:\Users\YourUsername\.cache\huggingface\hub\`  
> Every run after that loads from cache instantly.

---

## Using Your Own Image

Place your image in the same folder as `run_llava.py` and update this line:
```python
image = Image.open("your_image.png")
```
Supports `.jpg`, `.png`, and most common formats.

To use an image from a different folder, provide the full path:
```python
image = Image.open(r"C:\Users\YourUsername\Pictures\photo.jpg")
```

---

## Troubleshooting

| Error | Fix |
|---|---|
| `No such file or directory: 'image.jpg'` | Image not in same folder as script, or wrong filename/extension |
| `No module named 'einops'` | Run `pip install einops` |
| `NumPy 2.x` warning / crash | Run `pip install "numpy<2"` |
| `flash_attn` not installed error | Add `attn_implementation="eager"` to `load_pretrained_model(...)` |
| `nvcc` not recognized | Add CUDA `bin` and `libnvvp` folders to system PATH |
| `CUDA out of memory` | Add `load_in_4bit=True` to `load_pretrained_model(...)` args (also run `pip install bitsandbytes==0.43.1`) |
| Slow responses | Normal on CPU — expect 30–120s per response |

---
