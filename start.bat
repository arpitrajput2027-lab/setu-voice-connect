@echo off
title AI Voice Connect Launcher

cd /d "%~dp0"

echo ====================================
echo     AI VOICE CONNECT - STARTUP
echo ====================================

echo Starting STT Service...
start "STT - 8002" cmd /k "venv\Scripts\python.exe -m uvicorn services.stt.main:app --host 127.0.0.1 --port 8002"

echo Starting Translation Service...
start "MT - 8003" wsl.exe -d Ubuntu-24.04 bash -lc "source ~/ai-environments/translation/bin/activate && cd /mnt/d/ai-voice-connect && python -m uvicorn services.translation.main:app --host 0.0.0.0 --port 8003"

echo Starting TTS Service...
start "TTS - 8004" cmd /k "cd /d services\tts && .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8004"

echo Starting Main Backend...
start "Backend - 8000" cmd /k "venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem"

echo ====================================
echo All startup commands launched.
echo Check service terminals for errors.
echo ====================================

pause