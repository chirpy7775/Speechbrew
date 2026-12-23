@echo off
setlocal ENABLEEXTENSIONS ENABLEDELAYEDEXPANSION

rem Base directories relative to this script
set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR%"=="" set "PROJECT_DIR=.\"

set "VENV_DIR=%PROJECT_DIR%whisper_env"
set "AUDIO_DIR=%PROJECT_DIR%audio"
set "OUTPUT_DIR=%PROJECT_DIR%transcriptions"
set "FFMPEG=C:\PortableApps\ffmpeg\bin\ffmpeg.exe"

if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo "[ERROR] Virtual environment not found at %VENV_DIR%."
    echo "Run setup_whisper_env.bat first."
    pause
    exit /b 1
)

if "%~1"=="" (
    echo.
    echo "[USAGE] Drag and drop video/audio files onto %~nx0"
    echo "or run: %~nx0 ^"path\to\file1^" ^"path\to\file2^""
    pause
    exit /b 0
)

if not exist "%FFMPEG%" (
    echo "[ERROR] ffmpeg not found at %FFMPEG%."
    echo "Update the FFMPEG path near the top of %~nx0."
    pause
    exit /b 1
)

mkdir "%AUDIO_DIR%" >nul 2>nul
mkdir "%OUTPUT_DIR%" >nul 2>nul

call "%VENV_DIR%\Scripts\activate.bat"
if errorlevel 1 (
    echo "[ERROR] Failed to activate virtual environment."
    pause
    exit /b 1
)

where whisper >nul 2>nul
if errorlevel 1 (
    echo "[ERROR] whisper CLI not found in environment."
    echo "Run setup_whisper_env.bat and reinstall dependencies."
    pause
    exit /b 1
)

echo "[INFO] Starting transcription..."
echo.

:ARG_LOOP
if "%~1"=="" goto :POST_LOOP
call :process_file "%~f1"
shift
goto :ARG_LOOP

:POST_LOOP
call "%VENV_DIR%\Scripts\deactivate.bat" >nul 2>nul
echo.
echo "[DONE] Check %OUTPUT_DIR% for transcription files."
pause
exit /b 0

:process_file
set "INPUT=%~1"
if not exist "%INPUT%" (
    echo "[WARN] Skipping %INPUT% (not found)."
    goto :EOF
)

set "BASENAME=%~n1"
set "EXT=%~x1"
set "AUDIO_OUT=%AUDIO_DIR%\%BASENAME%.wav"

echo "----------------------------------------"
echo "[FILE] %INPUT%"

if /I "%EXT%"==".wav" (
    echo "[STEP] Normalizing audio to 16kHz mono."
    "%FFMPEG%" -y -i "%INPUT%" -ar 16000 -ac 1 -c:a pcm_s16le "%AUDIO_OUT%" >nul 2>&1
) else (
    echo "[STEP] Extracting audio track via ffmpeg."
    "%FFMPEG%" -y -i "%INPUT%" -vn -ar 16000 -ac 1 -c:a pcm_s16le "%AUDIO_OUT%" >nul 2>&1
)
if errorlevel 1 (
    echo "[ERROR] Audio conversion failed; skipping."
    goto :FINALIZE
)

echo "[STEP] Running Whisper transcription."

whisper "%AUDIO_OUT%" ^
  --model large-v3 ^
  --language ru ^
  --device cuda ^
  --fp16 True ^
  --temperature 0.0 ^
  --temperature_increment_on_fallback 0.2 ^
  --condition_on_previous_text False ^
  --compression_ratio_threshold 2.6 ^
  --logprob_threshold -1.2 ^
  --no_speech_threshold 0.5 ^
  --hallucination_silence_threshold 0.3 ^
  --beam_size 8 ^
  --best_of 3 ^
  --threads 8

if errorlevel 1 (
    echo "[ERROR] Whisper failed on %INPUT%."
    goto :FINALIZE
)

echo "[OK] Finished %INPUT%."

:FINALIZE
echo "----------------------------------------"
goto :EOF
