@echo off
REM ===============================
REM 🎬 Merge Avatar Videos
REM ===============================

set VIDEODIR=Avatar/Videos
set LISTFILE=%VIDEODIR%/videos.txt
set OUTFILE=%VIDEODIR%/final_dialog.mp4

del %LISTFILE% >nul 2>&1
for %%F in (%VIDEODIR%/line_*.mp4) do (
    echo file '%%F' >> %LISTFILE%
)

ffmpeg -f concat -safe 0 -i %LISTFILE% -c copy %OUTFILE%

echo ✅ Финальное видео готово: %OUTFILE%
pause
