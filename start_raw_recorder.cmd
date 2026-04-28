@echo off
setlocal

cd /d "%~dp0"

set "APP_PY=%~dp0.venv\Scripts\python.exe"
set "APP_MAIN=%~dp0recorder_main.py"

if not exist "%APP_PY%" (
    echo [SoloMic Raw Recorder] Virtual environment not found:
    echo %APP_PY%
    pause
    exit /b 1
)

if not exist "%APP_MAIN%" (
    echo [SoloMic Raw Recorder] recorder_main.py not found:
    echo %APP_MAIN%
    pause
    exit /b 1
)

start "" "%APP_PY%" "%APP_MAIN%"
exit /b 0
