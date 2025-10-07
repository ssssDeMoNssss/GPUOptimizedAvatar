# ------------------------------
# Скрипт восстановления и подготовки WSL2
# ------------------------------

Write-Host "⚡ Начинаем восстановление WSL..." -ForegroundColor Cyan

# 1️⃣ Удаляем старые дистрибутивы Ubuntu
$distros = @("Ubuntu", "Ubuntu-20.04", "Ubuntu-22.04")
foreach ($distro in $distros) {
    if (wsl -l -q | Select-String -Pattern $distro) {
        Write-Host "Удаляем дистрибутив: $distro" -ForegroundColor Yellow
        wsl --unregister $distro
    }
}

# 2️⃣ Отключаем старые компоненты WSL
Write-Host "Отключаем компоненты WSL..." -ForegroundColor Yellow
dism.exe /online /disable-feature /featurename:Microsoft-Windows-Subsystem-Linux /norestart
dism.exe /online /disable-feature /featurename:VirtualMachinePlatform /norestart

Write-Host "Перезагрузите компьютер и запустите этот скрипт снова для продолжения." -ForegroundColor Green
Write-Host "После перезагрузки запустите скрипт повторно для чистой установки WSL2." -ForegroundColor Green
