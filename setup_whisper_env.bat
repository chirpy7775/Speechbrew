@echo off
setlocal ENABLEEXTENSIONS ENABLEDELAYEDEXPANSION

rem Detect project directory based on script location
set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR%"=="" set "PROJECT_DIR=.\"

set "VENV_DIR=%PROJECT_DIR%whisper_env"
set "PYTHON_CMD="

rem Try python.exe then py.exe
for %%P in (python.exe py.exe) do (
    where %%P >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_CMD=%%P"
        goto :python_found
    )
)

echo [ERROR] Python 3.10+ not found on PATH. Install it and rerun.
pause
exit /b 1

:python_found
echo [INFO] Using Python command: %PYTHON_CMD%

if exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [INFO] Virtual environment already exists at "%VENV_DIR%".
) else (
    echo [INFO] Creating virtual environment in "%VENV_DIR%".
    %PYTHON_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call "%VENV_DIR%\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

echo [INFO] Upgrading pip, setuptools, wheel.
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [ERROR] Failed to upgrade pip.
    pause
    exit /b 1
)

echo [INFO] Installing PyTorch.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch packages.
    pause
    exit /b 1
)

echo [INFO] Installing Whisper and helpers.
pip install openai-whisper pydub ffmpeg-python
if errorlevel 1 (
    echo [ERROR] Failed to install Whisper dependencies.
    pause
    exit /b 1
)

echo [SUCCESS] Whisper environment ready at "%VENV_DIR%".
pause
exit /b 0
