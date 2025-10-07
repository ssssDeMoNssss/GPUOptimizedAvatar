@echo off
REM ===============================
REM 🗣️ Talk with Avatar
REM ===============================

set MODEL=Models/Checkpoints/stable-diffusion-v1-5
set LORA=Models/LoRA/your_name.safetensors
set OUTIMG=Avatar/Images/avatar_face.png
set OUTAUDIO=Avatar/Audio/avatar_voice.wav
set OUTVIDEO=Avatar/Videos/avatar_video.mp4
set NEGATIVE=blurry, low quality, distorted, bad anatomy

set /p USER_TEXT=Введите текст, который должен сказать аватар: 

C:\AvatarProject\avatar_env\Scripts\python.exe Scripts/kohya_ss/gen_img_diffusers.py ^
  --pretrained_model_name_or_path=%MODEL% ^
  --lora_model_path=%LORA% ^
  --prompt="portrait of [your_name], ultra realistic, front view, neutral expression" ^
  --negative_prompt="%NEGATIVE%" ^
  --output_dir=Avatar/Images ^
  --steps=30 ^
  --guidance_scale=7.5 ^
  --width=512 ^
  --height=512 ^
  --seed=42 ^
  --file_name=avatar_face.png

tts --text "%USER_TEXT%" ^
    --model_name tts_models/ru/mai/tacotron2-DDC ^
    --out_path %OUTAUDIO%

C:\AvatarProject\avatar_env\Scripts\python.exe Scripts/Wav2Lip/inference.py ^
  --checkpoint_path Scripts/Wav2Lip/checkpoints/wav2lip_gan.pth ^
  --face %OUTIMG% ^
  --audio %OUTAUDIO% ^
  --outfile %OUTVIDEO%

echo ✅ Видео готово: %OUTVIDEO%
pause
