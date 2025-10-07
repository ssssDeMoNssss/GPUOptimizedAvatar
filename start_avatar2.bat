@echo off
REM ===============================
REM 🚀 Start Avatar (Streamlit Auto-Launcher)
REM ===============================

REM 1. Путь к python в твоём окружении
set PYTHON=C:\AvatarProject\avatar_env\Scripts\python.exe

REM 2. Ищем подходящий .py файл в корневой папке
set TARGET=
for %%F in (*.py) do (
    REM Проверяем, содержит ли файл import streamlit
    findstr /i "import streamlit" "%%F" >nul 2>&1
    if %errorlevel%==0 (
        set TARGET=%%F
        goto :found
    )
)

:found
if "%TARGET%"=="" (
    echo ❌ Не найден Streamlit-скрипт в текущей папке
    pause
    exit /b
)

echo ✅ Найден Streamlit-скрипт: %TARGET%
echo 🚀 Запуск через Streamlit...

REM 4. Запуск
streamlit run %TARGET%
pause
