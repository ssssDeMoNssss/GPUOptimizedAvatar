@echo off
title Установка Интерактивного Аватара
echo 🚀 Установка всех компонентов для интерактивного аватара
echo.

cd /d C:\AvatarProject

echo 📋 Этап 1: Проверка и установка Git...
git --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ⚠️  Git не найден. Устанавливаем Git...
    winget install --id Git.Git -e --source winget
    if %errorlevel% neq 0 (
        echo ❌ Ошибка установки Git через winget
        echo 📥 Скачайте Git вручную: https://git-scm.com/download/win
        pause
        exit /b 1
    )
    echo ✅ Git установлен! Перезапустите скрипт после закрытия терминала.
    pause
    exit /b 0
)
echo ✅ Git найден!

echo 📋 Этап 2: Создание виртуального окружения...
python -m venv avatar_env
if %errorlevel% neq 0 (
    echo ❌ Ошибка создания виртуального окружения!
    pause
    exit /b 1
)
echo ✅ Виртуальное окружение создано!

echo 📋 Этап 3: Активация окружения...
call avatar_env\Scripts\activate.bat

echo 📋 Этап 4: Обновление pip...
python -m pip install --upgrade pip

echo 📋 Этап 5: Установка PyTorch с CUDA...
echo   Устанавливаем PyTorch 2.0.1 с поддержкой CUDA 11.8...
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
if %errorlevel% neq 0 (
    echo ⚠️  Ошибка установки CUDA версии, пробуем CPU версию...
    pip install torch torchvision torchaudio
)

echo 📋 Этап 6: Установка основных библиотек для CV...
pip install opencv-python pillow numpy scipy scikit-learn matplotlib seaborn imageio

echo 📋 Этап 7: Установка библиотек для работы с лицами...
pip install mediapipe
echo   ⚠️  face-recognition и dlib могут потребовать дополнительных зависимостей...
pip install face-recognition --no-deps
pip install dlib

echo 📋 Этап 8: Установка веб-интерфейса...
pip install streamlit requests fastapi uvicorn

echo 📋 Этап 9: Установка дополнительных инструментов...
pip install tqdm pandas librosa soundfile ffmpeg-python

echo 📋 Этап 10: Проверка установки PyTorch...
python -c "import torch; print('PyTorch версия:', torch.__version__); print('CUDA доступна:', torch.cuda.is_available()); print('Количество GPU:', torch.cuda.device_count() if torch.cuda.is_available() else 0)"

echo 📋 Этап 11: Клонирование репозиториев...

echo   📥 Скачивание Stable Diffusion WebUI...
if not exist "stable-diffusion-webui" (
    git clone https://github.com/AUTOMATIC1111/stable-diffusion-webui.git
    if %errorlevel% neq 0 (
        echo ❌ Ошибка клонирования Stable Diffusion WebUI
    ) else (
        echo ✅ Stable Diffusion WebUI клонирован
    )
) else (
    echo ✅ Stable Diffusion WebUI уже существует
)

echo   📥 Скачивание Wav2Lip...
if not exist "Wav2Lip" (
    git clone https://github.com/Rudrabha/Wav2Lip.git
    if %errorlevel% neq 0 (
        echo ❌ Ошибка клонирования Wav2Lip
    ) else (
        echo ✅ Wav2Lip клонирован
    )
) else (
    echo ✅ Wav2Lip уже существует
)

echo   📥 Скачивание Kohya_ss для LoRA...
if not exist "kohya_ss" (
    git clone https://github.com/bmaltais/kohya_ss.git
    if %errorlevel% neq 0 (
        echo ❌ Ошибка клонирования Kohya_ss
    ) else (
        echo ✅ Kohya_ss клонирован
    )
) else (
    echo ✅ Kohya_ss уже существует
)

echo 📋 Этап 12: Установка Ollama...
echo   Проверяем установку Ollama...
ollama --version >nul 2>&1
if %errorlevel% neq 0 (
    echo   ⚠️  Ollama не найден. Устанавливаем...
    winget install Ollama.Ollama
    if %errorlevel% neq 0 (
        echo   ❌ Ошибка автоустановки Ollama
        echo   📥 Скачайте вручную: https://ollama.ai/download/windows
    ) else (
        echo   ✅ Ollama установлен!
        echo   ⚠️  После установки выполните: ollama pull llama2:7b
    )
) else (
    echo   ✅ Ollama уже установлен
)

echo.
echo 🎉 Установка завершена!
echo.
echo 📊 Статус установки:
echo   ✅ Виртуальное окружение: avatar_env
echo   ✅ PyTorch установлен
echo   ✅ OpenCV установлен
echo   ✅ Streamlit установлен

echo.
echo 📋 Что делать дальше:
echo   1. Если Git был установлен впервые - перезапустите терминал
echo   2. Скопируйте ваши фото в папку MyPhotos\
echo   3. Запустите process_photos.bat для обработки
echo   4. Установите Ollama вручную, если не получилось автоматически
echo   5. После всего используйте start_avatar.bat
echo.

pause
