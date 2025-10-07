@echo off
title GPU-Оптимизированный Аватар (RTX 3070 Ti + GTX 1080 Ti)
echo 🚀 Запуск GPU-оптимизированной системы аватара
echo.

REM Переходим в папку проекта
cd /d "%~dp0"

echo 📋 Проверка GPU и CUDA...
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.device_count()}'); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"
if %errorlevel% neq 0 (
    echo ❌ Ошибка проверки GPU!
    pause
    exit /b 1
)

echo.
echo 📋 Проверка CuPy...
python -c "import cupy as cp; print(f'CuPy: {cp.__version__}')" 2>nul
if %errorlevel% neq 0 (
    echo ⚠️  CuPy не установлен, устанавливаем...
    pip install cupy-cuda11x
)

echo.
echo 📋 Проверка структуры проекта...
if not exist "gpu_optimized_avatar.py" (
    echo ❌ Файл gpu_optimized_avatar.py не найден!
    echo    Убедитесь, что вы находитесь в папке проекта.
    pause
    exit /b 1
)

if not exist "avatar_env" (
    echo ❌ Виртуальное окружение не найдено!
    echo    Сначала запустите install_fixed.bat
    pause
    exit /b 1
)

echo ✅ Структура проекта корректна

echo 📋 Активация Python окружения...
call avatar_env\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo ❌ Ошибка активации виртуального окружения!
    pause
    exit /b 1
)

echo ✅ Окружение активировано

echo 📋 Проверка GPU зависимостей...
python -c "import torch, cupy, cv2, numpy; print('✅ Все GPU библиотеки доступны')" 2>nul
if %errorlevel% neq 0 (
    echo ⚠️  Некоторые GPU зависимости отсутствуют
    echo    Устанавливаем недостающие библиотеки...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    pip install cupy-cuda11x opencv-contrib-python
)

echo 🤖 Проверка Ollama...
ollama --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ⚠️  Ollama не найден или не запущен
    echo    Установите Ollama с https://ollama.ai/download/windows
    echo    После установки выполните: ollama pull llama2:7b
    echo.
    set /p continue="Продолжить без Ollama? (y/n): "
    if /i not "%continue%"=="y" (
        echo Запуск отменен.
        pause
        exit /b 0
    )
) else (
    echo ✅ Ollama найден
    echo 🤖 Запуск Ollama в фоновом режиме...
    start "Ollama Server" /min cmd /c "ollama serve"
    timeout /t 5 >nul
)

echo 🎨 Проверка Stable Diffusion WebUI...
if exist "stable-diffusion-webui\webui-user.bat" (
    echo ✅ Stable Diffusion WebUI найден
    echo 🎨 Запуск Stable Diffusion WebUI в фоновом режиме...
    start "Stable Diffusion" /min cmd /c "cd /d stable-diffusion-webui && webui-user.bat"
    timeout /t 15 >nul
) else (
    echo ⚠️  Stable Diffusion WebUI не найден
    echo    Скачайте его с https://github.com/AUTOMATIC1111/stable-diffusion-webui
    echo.
    set /p continue="Продолжить без Stable Diffusion? (y/n): "
    if /i not "%continue%"=="y" (
        echo Запуск отменен.
        pause
        exit /b 0
    )
)

echo.
echo 🚀 ЗАПУСК GPU-ОПТИМИЗИРОВАННОГО АВАТАРА
echo ========================================
echo.
echo 🎮 GPU: RTX 3070 Ti + GTX 1080 Ti
echo 🖥️  CPU: 32 потока
echo 🔥 CuPy: Ускорение
echo 🧠 PyTorch: GPU режим
echo.
echo 🌐 После запуска откройте браузер на http://localhost:8501
echo.
echo ⚠️  Для остановки нажмите Ctrl+C в этом окне
echo.

streamlit run gpu_optimized_avatar.py --server.port 8501 --server.address localhost

echo.
echo 👋 GPU-аватар остановлен
pause
