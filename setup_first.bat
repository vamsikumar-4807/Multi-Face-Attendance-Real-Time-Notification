@echo off
title Face Attendance — First Time Setup
color 0B

echo.
echo  ============================================================
echo    FACE ATTENDANCE SYSTEM — First Time Setup
echo  ============================================================
echo.

cd /d "%~dp0"

:: ── Install ngrok via winget ────────────────────────────────────────────────
echo  Installing ngrok...
winget install ngrok.ngrok --silent --accept-package-agreements --accept-source-agreements
if %errorlevel% neq 0 (
    echo.
    echo  [!] winget install failed. Trying choco...
    choco install ngrok -y 2>nul
)

echo.
echo  ============================================================
echo    SETUP COMPLETE!
echo  ============================================================
echo.
echo  NEXT STEPS:
echo  1. Sign up FREE at https://ngrok.com
echo  2. Copy your auth token from: https://dashboard.ngrok.com/get-started/your-authtoken
echo  3. Run this command (paste your token):
echo.
echo       ngrok config add-authtoken YOUR_TOKEN_HERE
echo.
echo  4. Then double-click run_app.bat to launch the app + get a public URL!
echo.
pause
