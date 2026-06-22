@echo off
title Face Attendance System — Launcher
color 0A

echo.
echo  ============================================================
echo    FACE ATTENDANCE SYSTEM — Auto Launcher
echo  ============================================================
echo.

:: ── Ensure we are in the right directory ───────────────────────────────────
cd /d "%~dp0"

:: ── Step 1: Activate virtual environment (.venv with Python 3.11) ──────────
if exist ".venv\Scripts\activate.bat" (
    echo  [1/4] Activating virtual environment (Python 3.11)...
    call .venv\Scripts\activate.bat
) else (
    echo  [ERROR] .venv not found! Please run setup_first.bat first.
    pause
    exit /b 1
)

:: ── Step 2: Start Flask app in background ──────────────────────────────────
echo  [2/4] Starting Flask app on http://localhost:5000 ...
start "Flask - Face Attendance" /min python app.py

:: Wait for Flask to boot
timeout /t 3 /nobreak >nul

:: ── Step 3: Check if ngrok is installed ────────────────────────────────────
echo  [3/4] Checking ngrok...
where ngrok >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo  [!] ngrok not found.
    echo      Run setup_first.bat to install it automatically.
    echo.
    echo  [4/4] Opening app locally at http://localhost:5000
    start http://localhost:5000
    pause
    exit /b
)

:: ── Step 4: Launch ngrok tunnel ────────────────────────────────────────────
echo  [4/4] Starting ngrok tunnel...
echo.
echo  ============================================================
echo    YOUR PUBLIC URL will appear below.
echo    Look for the line that says "Forwarding"
echo    e.g.  https://abc123.ngrok-free.app  ->  http://localhost:5000
echo    Share that URL with anyone to show your live app!
echo  ============================================================
echo.
ngrok http 5000

pause
