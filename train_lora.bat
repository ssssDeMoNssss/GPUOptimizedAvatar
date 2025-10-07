@echo off
REM ===============================
REM 🚀 LoRA Training Script (Windows)
REM ===============================

REM 1. Переходим в папку kohya_ss
cd Scripts\kohya_ss

REM 2. Запускаем обучение LoRA через python из avatar_env
C:\AvatarProject\avatar_env\Scripts\python.exe -m accelerate launch train_network.py ^
  --pretrained_model_name_or_path="../../Models/Checkpoints/stable-diffusion-v1-5" ^
  --train_data_dir="../../LoRA_Training/your_name" ^
  --output_dir="../../Models/LoRA" ^
  --logging_dir="../../Logs" ^
  --network_module=networks.lora ^
  --resolution=512,512 ^
  --train_batch_size=4 ^
  --learning_rate=1e-4 ^
  --max_train_steps=6000 ^
  --save_every_n_steps=1000 ^
  --mixed_precision=fp16 ^
  --cache_latents

pause
