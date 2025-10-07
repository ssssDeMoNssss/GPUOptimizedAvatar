@echo off
REM ===============================
REM 🎨 Batch Image Generation with LoRA
REM ===============================

cd Scripts\kohya_ss

set MODEL=../../Models/Checkpoints/stable-diffusion-v1-5
set LORA=../../Models/LoRA/your_name.safetensors
set OUTDIR=../../Avatar/Images
set PROMPT=portrait of [your_name], ultra realistic, cinematic lighting, 4k
set NEGATIVE=blurry, low quality, distorted, bad anatomy
set STEPS=30
set SCALE=7.5
set WIDTH=512
set HEIGHT=512

for %%S in (42 77 101 1234 5678 2023 31415 99999 2024 54321) do (
    echo 🔹 Генерация с сидом %%S ...
    C:\AvatarProject\avatar_env\Scripts\python.exe gen_img_diffusers.py ^
      --pretrained_model_name_or_path=%MODEL% ^
      --lora_model_path=%LORA% ^
      --prompt="%PROMPT%" ^
      --negative_prompt="%NEGATIVE%" ^
      --output_dir=%OUTDIR% ^
      --steps=%STEPS% ^
      --guidance_scale=%SCALE% ^
      --width=%WIDTH% ^
      --height=%HEIGHT% ^
      --seed=%%S
)

pause
