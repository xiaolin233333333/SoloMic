@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [SoloMic] 未找到项目虚拟环境：.venv\Scripts\python.exe
    echo.
    echo 请先联系开发者，或重新初始化项目环境。
    pause
    exit /b 1
)

start "" ".venv\Scripts\python.exe" "main.py"
exit /b 0
