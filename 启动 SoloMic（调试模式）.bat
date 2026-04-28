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

echo [SoloMic] 正在启动调试模式...
echo.
".venv\Scripts\python.exe" "main.py"
echo.
echo [SoloMic] 程序已退出。
pause
