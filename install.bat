@echo off
title Установка Интерактивного Аватара
echo 🚀 Установка всех компонентов для интерактивного аватара
echo.

cd /d C:\AvatarProject

echo 📋 Этап 1: Создание виртуального окружения...
python -m venv avatar_env
if %errorlevel% neq 0 (
    echo ❌ Ошибка создания виртуального окружения!
    pause
    exit /b 1
)

echo ✅ Виртуальное окружение создано!

echo 📋 Этап 2: Активация окружения...
call avatar_env\Scripts\activate.bat

echo 📋 Этап 3: Обновление pip...
python -m pip install --upgrade pip

echo 📋 Этап 4: Установка PyTorch с CUDA...
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

echo 📋 Этап 5: Установка основных зависимостей...
pip install -r requirements.txt

echo 📋 Этап 6: Проверка установки CUDA...
python -c "import torch; print('CUDA доступна:', torch.cuda.is_available()); print('Количество GPU:', torch.cuda.device_count())"

echo 📋 Этап 7: Клонирование репозиториев...

echo   📥 Скачивание Stable Diffusion WebUI...
git clone https://github.com/AUTOMATIC1111/stable-diffusion-webui.git
if %errorlevel% neq 0 (
    echo ❌ Ошибка клонирования Stable Diffusion WebUI
)

echo   📥 Скачивание Wav2Lip...
git clone https://github.com/Rudrabha/Wav2Lip.git
if %errorlevel% neq 0 (
    echo ❌ Ошибка клонирования Wav2Lip
)

echo   📥 Скачивание Kohya_ss для LoRA...
git clone https://github.com/bmaltais/kohya_ss.git
if %errorlevel% neq 0 (
    echo ❌ Ошибка клонирования Kohya_ss
)

echo 📋 Этап 8: Установка Ollama...
echo   ⚠️  Скачайте и установите Ollama с https://ollama.ai/download/windows
echo   ⚠️  После установки запустите: ollama pull llama2:7b
echo.

echo 🎉 Установка завершена!
echo.
echo 📋 Что делать дальше:
echo   1. Скопируйте ваши фото в папку MyPhotos\
echo   2. Запустите process_photos.bat для обработки
echo   3. После обработки используйте start_avatar.bat
echo.

pause
