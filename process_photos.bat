@echo off
title Обработка Фотографий для Аватара
echo 📸 Начинаем обработку ваших фотографий...
echo.

cd /d C:\AvatarProject\Scripts
call ..\avatar_env\Scripts\activate.bat

echo ⚠️  ВНИМАНИЕ: Убедитесь, что ваши фото находятся в папке MyPhotos
echo 💡 Процесс может занять 4-6 часов
echo.
set /p continue="Продолжить? (y/n): "
if /i "%continue%"=="y" (
    python avatar_processor.py
) else (
    echo Обработка отменена.
)

pause
