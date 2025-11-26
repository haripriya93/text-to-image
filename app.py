import os
import json
from datetime import datetime

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw
import streamlit as st

# ------------------------------
# 1. Load the model (cached already)
# ------------------------------
@st.cache_resource
def load_pipeline():
    # Same model you already downloaded
    model_id = "sd-legacy/stable-diffusion-v1-5"

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        safety_checker=None,   # keeping it simple (we'll use a manual prompt filter)
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    return pipe, device


# ------------------------------
# 2. Prompt helpers
# ------------------------------
def build_prompt(base_prompt: str, style: str) -> str:
    style_map = {
        "None": "",
        "Photorealistic": ", ultra realistic, 8k, DSLR, professional photography, highly detailed",
        "Artistic Painting": ", oil painting, brush strokes, artstation, dramatic lighting, highly detailed",
        "Cartoon": ", 2d illustration, cartoon style, bold outlines, flat colors",
        "Anime": ", anime style, vibrant colors, sharp lines, studio quality"
    }
    return base_prompt + style_map.get(style, "")


def add_watermark(img: Image.Image, text: str = "AI Generated"):
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    margin = 10
    # bottom-right corner
    draw.text((w - 150, h - 30), text)
    return img


# Simple content filter (very basic keyword check)
BLOCKED_KEYWORDS = [
    "nude", "nudity", "nsfw", "blood", "gore",
    "kill", "murder", "suicide", "sex", "porn",
]


def is_prompt_allowed(prompt: str) -> bool:
    p = prompt.lower()
    return not any(word in p for word in BLOCKED_KEYWORDS)


# ------------------------------
# 3. Streamlit UI
# ------------------------------
pipe, device = load_pipeline()

st.set_page_config(page_title="AI Text-to-Image Generator", layout="wide")

st.title("🖼️ AI-Powered Text-to-Image Generator")
st.caption("Open-source Stable Diffusion • PyTorch • Streamlit")

st.markdown(
    """
This app generates images from text prompts using an open-source Stable Diffusion model.  
All images are watermarked as **AI Generated** and stored locally with metadata.
"""
)

with st.sidebar:
    st.header("⚙️ Generation Settings")
    num_images = st.slider("Number of images", 1, 4, 1)
    guidance_scale = st.slider("Guidance scale (prompt strength)", 3.0, 15.0, 7.5)
    steps = st.slider("Inference steps (quality vs speed)", 10, 50, 25)
    style = st.selectbox(
        "Style",
        ["None", "Photorealistic", "Artistic Painting", "Cartoon", "Anime"]
    )
    negative_prompt = st.text_input(
        "Negative prompt",
        "blurry, low quality, distorted, extra limbs, watermark, text"
    )
    base_filename = st.text_input("Base filename (optional)", "generated")

st.info(
    f"Running on **{device.upper()}**. "
    "On CPU, generation may take 30–90 seconds per image. On GPU it's much faster."
)

prompt = st.text_area(
    "Enter your text prompt",
    "a futuristic city at sunset, highly detailed, 4k"
)

generate_button = st.button("✨ Generate Images")

if generate_button:
    if not prompt.strip():
        st.error("Please enter a prompt.")
    elif not is_prompt_allowed(prompt):
        st.error("Your prompt seems to contain disallowed content. Please try a safer description.")
    else:
        final_prompt = build_prompt(prompt, style)

        st.write("**Final prompt used:**")
        st.code(final_prompt, language="text")

        st.write("⏱️ *Estimated*: On CPU ~30–90s per image, on GPU ~5–15s per image.")

        with st.spinner("Generating images... this may take some time."):
            result = pipe(
                [final_prompt] * num_images,
                negative_prompt=[negative_prompt] * num_images,
                guidance_scale=guidance_scale,
                num_inference_steps=steps
            )
            images = result.images

        # Save outputs with metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("outputs", timestamp)
        os.makedirs(output_dir, exist_ok=True)

        metadata = {
            "prompt": prompt,
            "final_prompt": final_prompt,
            "negative_prompt": negative_prompt,
            "timestamp": timestamp,
            "num_images": num_images,
            "guidance_scale": guidance_scale,
            "steps": steps,
            "style": style,
            "device": device,
        }

        with open(os.path.join(output_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        st.success(f"Generated {num_images} image(s). Saved in folder: `{output_dir}`")

        cols = st.columns(num_images)
        for i, (col, img) in enumerate(zip(cols, images), start=1):
            img = add_watermark(img)

            png_path = os.path.join(output_dir, f"{base_filename}_{i}.png")
            jpg_path = os.path.join(output_dir, f"{base_filename}_{i}.jpg")

            img.save(png_path)
            img.convert("RGB").save(jpg_path, "JPEG", quality=95)

            with col:
                st.image(img, caption=f"Image {i}")
                st.download_button(
                    "Download PNG",
                    data=open(png_path, "rb"),
                    file_name=os.path.basename(png_path),
                    mime="image/png",
                    key=f"png_{i}",
                )
                st.download_button(
                    "Download JPEG",
                    data=open(jpg_path, "rb"),
                    file_name=os.path.basename(jpg_path),
                    mime="image/jpeg",
                    key=f"jpg_{i}",
                )

st.markdown("---")
st.subheader("🧠 Ethical Use Guidelines")
st.markdown(
    """
- This tool is for **educational and creative** purposes only.  
- Do **not** generate harmful, illegal, hateful, or adult content.  
- All images are automatically watermarked with **"AI Generated"**.  
- Model outputs may reflect biases from training data; review outputs carefully before using them.
"""
)
