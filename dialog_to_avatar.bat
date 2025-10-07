@echo off
REM ===============================
REM 🎭 Dialogue-to-Avatar
REM ===============================

set MODEL=Models/Checkpoints/stable-diffusion-v1-5
set LORA=Models/LoRA/your_name.safetensors
set OUTIMG=Avatar/Images/avatar_face.png
set NEGATIVE=blurry, low quality, distorted, bad anatomy

set /p TEXTFILE=Введите имя текстового файла (например: dialogue.txt): 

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

setlocal enabledelayedexpansion
set COUNT=1

for /f "usebackq tokens=* delims=" %%L in ("%TEXTFILE%") do (
    set TEXT=%%L
    set OUTAUDIO=Avatar/Audio/line_!COUNT!.wav
    set OUTVIDEO=Avatar/Videos/line_!COUNT!.mp4

    tts --text "!TEXT!" ^
        --model_name tts_models/ru/mai/tacotron2-DDC ^
        --out_path !OUTAUDIO!

    C:\AvatarProject\avatar_env\Scripts\python.exe Scripts/Wav2Lip/inference.py ^
      --checkpoint_path Scripts/Wav2Lip/checkpoints/wav2lip_gan.pth ^
      --face %OUTIMG% ^
      --audio !OUTAUDIO! ^
      --outfile !OUTVIDEO!

    set /a COUNT+=1
)

echo ✅ Все строки обработаны!
pause
