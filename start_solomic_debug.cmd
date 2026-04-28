@echo off
setlocal

cd /d "%~dp0"

if exist "%~dp0.venv311\Scripts\python.exe" (
    set "APP_PY=%~dp0.venv311\Scripts\python.exe"
) else (
    set "APP_PY=%~dp0.venv\Scripts\python.exe"
)
set "APP_MAIN=%~dp0main.py"

if not exist "%APP_PY%" (
    echo [SoloMic] Virtual environment not found:
    echo %APP_PY%
    pause
    exit /b 1
)

if not exist "%APP_MAIN%" (
    echo [SoloMic] main.py not found:
    echo %APP_MAIN%
    pause
    exit /b 1
)

echo [SoloMic] Starting debug launcher...
echo.
"%APP_PY%" "%APP_MAIN%"
echo.
echo [SoloMic] Process exited.
pause
