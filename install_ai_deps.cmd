@echo off
setlocal
cd /d "%~dp0"

if exist ".venv311\Scripts\python.exe" (
    set "PYTHON_EXE=.venv311\Scripts\python.exe"
) else (
    echo [SoloMic] Cannot find .venv311\Scripts\python.exe
    echo Please run the base dependency setup first.
    pause
    exit /b 1
)

set "WHEEL_DIR=.tmp_pip\wheels"
set "TORCH_WHEEL=%WHEEL_DIR%\torch-2.1.2+cu121-cp311-cp311-win_amd64.whl"
set "AUDIO_WHEEL=%WHEEL_DIR%\torchaudio-2.1.2+cu121-cp311-cp311-win_amd64.whl"
set "TORCH_URL=https://download.pytorch.org/whl/cu121/torch-2.1.2%%2Bcu121-cp311-cp311-win_amd64.whl"
set "AUDIO_URL=https://download.pytorch.org/whl/cu121/torchaudio-2.1.2%%2Bcu121-cp311-cp311-win_amd64.whl"

mkdir "%WHEEL_DIR%" 2>nul

echo [SoloMic] Upgrading pip...
"%PYTHON_EXE%" -m pip install --upgrade pip

if not exist "%TORCH_WHEEL%" (
    echo [SoloMic] Downloading CUDA torch wheel. This is about 2.4GB and can be resumed.
    curl.exe -L -C - --retry 5 --retry-delay 10 -o "%TORCH_WHEEL%" "%TORCH_URL%"
    if errorlevel 1 goto failed
) else (
    echo [SoloMic] Found local torch wheel: %TORCH_WHEEL%
)

if not exist "%AUDIO_WHEEL%" (
    echo [SoloMic] Downloading CUDA torchaudio wheel.
    curl.exe -L -C - --retry 5 --retry-delay 10 -o "%AUDIO_WHEEL%" "%AUDIO_URL%"
    if errorlevel 1 goto failed
) else (
    echo [SoloMic] Found local torchaudio wheel: %AUDIO_WHEEL%
)

echo [SoloMic] Installing local CUDA wheels...
"%PYTHON_EXE%" -m pip install --force-reinstall --no-deps "%TORCH_WHEEL%" "%AUDIO_WHEEL%"
if errorlevel 1 goto failed

echo [SoloMic] Installing speaker AI packages...
"%PYTHON_EXE%" -m pip install --upgrade speechbrain==0.5.16 huggingface_hub==0.24.7 packaging==23.2 "silero-vad>=5,<6" scipy
if errorlevel 1 goto failed

echo.
echo [SoloMic] Checking CUDA availability...
"%PYTHON_EXE%" -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
echo.
echo [SoloMic] AI dependencies installed.
pause
exit /b 0

:failed
echo.
echo [SoloMic] AI dependency installation failed. You can rerun this script; wheel downloads will resume.
pause
exit /b 1
