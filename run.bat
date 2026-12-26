@echo off
chcp 65001 >nul
setlocal EnableExtensions
title He Thong Nhan Dien Ma Morse Qua Cu Chi Ban Tay

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

powershell -NoProfile -ExecutionPolicy Bypass -File "setup_env.ps1" -Action Ensure
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Khong the chuan bi moi truong Python. Vui long kiem tra ket noi mang va thong bao loi o tren.
    pause
    exit /b 1
)

set "SUBST_INFO=NONE"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -ExecutionPolicy Bypass -File "setup_env.ps1" -Action GetSubstDrive`) do (
    set "SUBST_INFO=%%I"
)

set "RUN_ROOT=%ROOT_DIR%"
set "UNMOUNT_DRV="
if "%SUBST_INFO:~0,8%"=="CREATED:" (
    set "RUN_ROOT=%SUBST_INFO:~8,2%"
    set "UNMOUNT_DRV=%SUBST_INFO:~8,2%"
) else if "%SUBST_INFO:~0,7%"=="REUSED:" (
    set "RUN_ROOT=%SUBST_INFO:~7,2%"
)

set "PYTHON_EXE="
if exist "%RUN_ROOT%\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%RUN_ROOT%\.venv\Scripts\python.exe"
) else if exist "%RUN_ROOT%\.python_portable\python.exe" (
    set "PYTHON_EXE=%RUN_ROOT%\.python_portable\python.exe"
)

if not defined PYTHON_EXE (
    echo [LOI] Khong tim thay Python sau khi thiet lap!
    if defined UNMOUNT_DRV subst %UNMOUNT_DRV% /d >nul 2>&1
    pause
    exit /b 1
)

:MENU
cls
echo ==============================================================
echo        CHON MO HINH NHAN DIEN MA MORSE QUA CU CHI TAY
echo ==============================================================
echo   [1] MediaPipe + FSM
echo   [2] MediaPipe + Bi-LSTM
echo   [3] YOLOv8
echo   [0] Thoat
echo ==============================================================
set "CHOICE="
set /p "CHOICE=Nhap lua chon (0-3): "

if "%CHOICE%"=="1" goto RUN_FSM
if "%CHOICE%"=="2" goto RUN_BILSTM
if "%CHOICE%"=="3" goto RUN_YOLO
if "%CHOICE%"=="0" goto CLEANUP_EXIT

echo.
echo Lua chon khong hop le. Vui long nhap 0, 1, 2 hoac 3.
timeout /t 2 >nul
goto MENU

:RUN_FSM
echo.
echo [INFO] Dang khoi dong MediaPipe + FSM...
pushd "%RUN_ROOT%\fsm\fsm"
"%PYTHON_EXE%" -c "import os,runpy,sys; p=os.path.abspath('main.py'); d=os.path.dirname(p); sys.path.insert(0,d); sys.argv=[p]; runpy.run_path(p,run_name='__main__')"
popd
echo.
pause
goto MENU

:RUN_BILSTM
echo.
echo [INFO] Dang khoi dong MediaPipe + Bi-LSTM...
pushd "%RUN_ROOT%\MediaPipe +Bi - LSTM"
"%PYTHON_EXE%" -c "import os,runpy,sys; p=os.path.abspath('app.py'); d=os.path.dirname(p); sys.path.insert(0,d); sys.argv=[p]; runpy.run_path(p,run_name='__main__')"
popd
echo.
pause
goto MENU

:RUN_YOLO
echo.
echo [INFO] Dang khoi dong YOLOv8...
pushd "%RUN_ROOT%\yolo_morse_hand\yolo_morse_hand"
"%PYTHON_EXE%" -c "import os,runpy,sys; p=os.path.abspath('main.py'); d=os.path.dirname(p); sys.path.insert(0,d); sys.argv=[p,'--yolo-only']; runpy.run_path(p,run_name='__main__')"
popd
echo.
pause
goto MENU

:CLEANUP_EXIT
if defined UNMOUNT_DRV subst %UNMOUNT_DRV% /d >nul 2>&1
exit /b 0
