# text-to-image
# AI-Powered Text-to-Image Generator .  
It uses an **open-source Stable Diffusion model**, runs **locally** using **PyTorch**, and provides a **Streamlit web interface** for users to generate and download AI-generated images.

---

 Features

- ✅ **Open-source text-to-image model** (Stable Diffusion v1.5 via `diffusers`)
- ✅ Runs **locally** with:
  - GPU (preferred) if available
  - CPU fallback (slower but works)
- ✅ streamlit app is used
- ✅ User can:
  - Enter text prompts
  - Choose the design,style of the respective image
  - Control:
    - Number of images
- ✅ Images:
  - Are displayed in the UI
  - Can be downloaded
  - Are automatically watermarked as **"AI Generated"**
- ✅ Basic content filtering for unsafe prompts
- ✅ Ethical AI usage guidelines included in the app & documentation

---

## 🧱 Architecture Overview

High-level flow:

1. (Streamlit)
   - Takes text prompt + style + settings
   - Shows generation progress and results
2. Backend  (PyTorch + Diffusers)
   - Loads Stable Diffusion v1.5 (`sd-legacy/stable-diffusion-v1-5`)
   - Runs on GPU if available
3. Generation & Post-processing
   - Builds a **final prompt** using prompt engineering (adds quality/style tokens)
   - Calls the diffusion pipeline to generate images
   - Adds an **AI Generated** watermark to each image




## 🖥️ Tech Stack

- **Language:** Python 3.11
- **Deep Learning Framework:** PyTorch
- **Model Library:** Hugging Face `diffusers`, `transformers`, `accelerate`
- **Model Used:** `sd-legacy/stable-diffusion-v1-5` (Stable Diffusion v1.5)
- **Web Framework:** Streamlit
- **Image Processing:** Pillow (PIL)

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPO_URL>
cd text2image
