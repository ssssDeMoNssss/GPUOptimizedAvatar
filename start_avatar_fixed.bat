@echo off
title Запуск Интерактивного Аватара (Исправленная версия)
echo 🚀 Запускаем систему интерактивного аватара...
echo.

REM Переходим в папку проекта
cd /d "%~dp0"

echo 📋 Проверка структуры проекта...
if not exist "interactive_avatar.py" (
    echo ❌ Файл interactive_avatar.py не найден!
    echo    Убедитесь, что вы находитесь в папке проекта.
    pause
    exit /b 1
)

if not exist "avatar_env" (
    echo ❌ Виртуальное окружение не найдено!
    echo    Сначала запустите install.bat или install_fixed.bat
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

echo 📋 Проверка зависимостей...
python -c "import streamlit, torch, cv2, numpy" 2>nul
if %errorlevel% neq 0 (
    echo ⚠️  Некоторые зависимости отсутствуют
    echo    Запускаем диагностику...
    python Scripts\fix_common_issues.py
    echo.
    echo    Если проблемы остались, запустите install_fixed.bat
    pause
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
    timeout /t 10 >nul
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

echo 💬 Запуск интерактивного интерфейса...
echo.
echo 🌐 После запуска откройте браузер на http://localhost:8501
echo.
echo ⚠️  Для остановки нажмите Ctrl+C в этом окне
echo.

streamlit run interactive_avatar.py --server.port 8501 --server.address localhost

echo.
echo 👋 Аватар остановлен
pause
