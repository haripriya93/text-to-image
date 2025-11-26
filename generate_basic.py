import os
import torch
from diffusers import StableDiffusionPipeline

print("✅ Script started")

def load_pipeline():
    # NEW MODEL ID (404 vachchinatini vadilesi idi use chestham)
    model_id = "sd-legacy/stable-diffusion-v1-5"

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print("⬇️ Loading model (first time this may take a few minutes)...")

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        safety_checker=None,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)

    print(f"✅ Model loaded, running on: {device}")
    return pipe, device

pipe, device = load_pipeline()

prompt = "a futuristic city at sunset, highly detailed, 4k"
print(f"🖼 Using prompt: {prompt}")

print("✨ Generating image, please wait...")
result = pipe(prompt)
image = result.images[0]

out_path = os.path.abspath("test_output.png")
image.save(out_path)

print(f"✅ Image saved as: {out_path}")
input("Press Enter to exit...")

