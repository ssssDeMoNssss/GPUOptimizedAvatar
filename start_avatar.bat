@echo off
title Запуск Интерактивного Аватара
echo 🚀 Запускаем систему интерактивного аватара...
echo.

cd /d C:\AvatarProject

echo 📋 Активация Python окружения...
call avatar_env\Scripts\activate.bat

echo 🤖 Запуск Ollama LLM...
start "Ollama Server" cmd /k "ollama serve"
timeout /t 10

echo 🎨 Запуск Stable Diffusion WebUI...
start "Stable Diffusion" cmd /k "cd /d C:\AvatarProject\stable-diffusion-webui & webui-user.bat"
timeout /t 15

echo 💬 Запуск интерактивного интерфейса...
cd ..
streamlit run interactive_avatar.py

pause
