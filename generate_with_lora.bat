@echo off
REM ===============================
REM 🖼️ Generate Images with LoRA
REM ===============================

cd Scripts\kohya_ss

C:\AvatarProject\avatar_env\Scripts\python.exe gen_img_diffusers.py ^
  --pretrained_model_name_or_path="../../Models/Checkpoints/stable-diffusion-v1-5" ^
  --lora_model_path="../../Models/LoRA/your_name.safetensors" ^
  --prompt="portrait of [your_name], ultra realistic, 4k, detailed" ^
  --negative_prompt="blurry, low quality, distorted, bad anatomy" ^
  --output_dir="../../Avatar/Images" ^
  --steps=30 ^
  --guidance_scale=7.5 ^
  --width=512 ^
  --height=512 ^
  --seed=42

pause
