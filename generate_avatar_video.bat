@echo off
REM ===============================
REM 🎬 Avatar Video Generator (Windows)
REM ===============================

REM 1. Активируем окружение
call activate_env.bat

REM 2. Пути
set MODEL=../../Models/Checkpoints/stable-diffusion-v1-5
set LORA=../../Models/LoRA/your_name.safetensors
set OUTIMG=../../Avatar/Images/avatar_face.png
set OUTAUDIO=../../Avatar/Audio/avatar_voice.wav
set OUTVIDEO=../../Avatar/Videos/avatar_video.mp4
set PROMPT=portrait of [your_name], ultra realistic, front view, neutral expression
set NEGATIVE=blurry, low quality, distorted, bad anatomy

REM 3. Генерация изображения с LoRA
echo 🖼️ Генерация изображения аватара...
python Scripts/kohya_ss/gen_img_diffusers.py ^
  --pretrained_model_name_or_path=%MODEL% ^
  --lora_model_path=%LORA% ^
  --prompt="%PROMPT%" ^
  --negative_prompt="%NEGATIVE%" ^
  --output_dir=../../Avatar/Images ^
  --steps=30 ^
  --guidance_scale=7.5 ^
  --width=512 ^
  --height=512 ^
  --seed=42 ^
  --file_name=avatar_face.png

REM 4. Синтез речи (пример с Coqui TTS)
echo 🎤 Генерация синтезированного голоса...
tts --text "Привет! Я твой цифровой аватар." ^
    --model_name tts_models/ru/mai/tacotron2-DDC ^
    --out_path %OUTAUDIO%

REM 5. Генерация видео с помощью Wav2Lip
echo 🎞️ Синхронизация губ и голоса...
python Scripts/Wav2Lip/inference.py ^
  --checkpoint_path Scripts/Wav2Lip/checkpoints/wav2lip_gan.pth ^
  --face %OUTIMG% ^
  --audio %OUTAUDIO% ^
  --outfile %OUTVIDEO%

echo ✅ Видео готово: %OUTVIDEO%
pause
