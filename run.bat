@echo off
title VeriHuman Studio - Cek AI & Local Humanizer
cd /d "%~dp0"
echo =========================================================
echo   VeriHuman Studio - AI Detector ^& Offline Humanizer
echo   Buka di Browser: http://127.0.0.1:8000
echo =========================================================
start "" "http://127.0.0.1:8000"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
