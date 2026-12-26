@echo off
title Morse Hand Decoder (MediaPipe + FSM)

REM Kiem tra neu python co san trong PATH
where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python main.py
    pause
    exit /b
)

REM Neu chua co trong PATH, su dung duong dan cai dat Python 3.11 mac dinh
set "PY_PATH=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%PY_PATH%" (
    "%PY_PATH%" main.py
    pause
    exit /b
)

echo [LOI] Khong tim thay Python!
echo Vui long kiem tra lai duong dan Python hoac tat App execution aliases trong Windows Settings.
pause
