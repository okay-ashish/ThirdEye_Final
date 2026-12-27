@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ========================================================================
echo   ThirdEye - Forensic Investigation Platform Launcher
echo ========================================================================
echo.

REM 1. Locate configured Python environment (never hardcoded to single user path)
set "RUN_PY="
if defined THIRDEYE_PYTHON (
    if exist "%THIRDEYE_PYTHON%" set "RUN_PY=%THIRDEYE_PYTHON%"
)
if not defined RUN_PY if exist "%~dp0.venv\Scripts\python.exe" set "RUN_PY=%~dp0.venv\Scripts\python.exe"
if not defined RUN_PY if exist "%~dp0.venv\python.exe" set "RUN_PY=%~dp0.venv\python.exe"
if not defined RUN_PY if exist "%~dp0venv\Scripts\python.exe" set "RUN_PY=%~dp0venv\Scripts\python.exe"
if not defined RUN_PY if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "RUN_PY=%CONDA_PREFIX%\python.exe"
if not defined RUN_PY if exist "%USERPROFILE%\anaconda3\envs\ThirdEye311\python.exe" set "RUN_PY=%USERPROFILE%\anaconda3\envs\ThirdEye311\python.exe"
if not defined RUN_PY if exist "%USERPROFILE%\miniconda3\envs\ThirdEye311\python.exe" set "RUN_PY=%USERPROFILE%\miniconda3\envs\ThirdEye311\python.exe"
if not defined RUN_PY (
    where python >nul 2>&1
    if %errorlevel%==0 set "RUN_PY=python"
)

if not defined RUN_PY (
    echo [ERROR] No valid Python environment found. Please run SETUP.bat first!
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)
echo [1/4] Python Runtime : %RUN_PY%

REM 2. Validate .env presence
if not exist "%~dp0.env" (
    echo [ERROR] Configuration file .env not found.
    echo         Please run SETUP.bat first ^(or copy .env.example to .env^).
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)

REM 3. Check MySQL connectivity before launching Flask
echo [2/4] Verifying database connectivity...
"%RUN_PY%" -c "import mysql.connector; env={k.strip():v.strip().strip(chr(34)).strip(chr(39)) for l in open('.env', encoding='utf-8') if '=' in l and not l.strip().startswith('#') for k,v in [l.split('=',1)]}; conn=mysql.connector.connect(host=env.get('THIRDEYE_DB_HOST','127.0.0.1'),port=int(env.get('THIRDEYE_DB_PORT','3306')),user=env.get('THIRDEYE_DB_USER','root'),password=env.get('THIRDEYE_DB_PASSWORD',''),database=env.get('THIRDEYE_DB_NAME','thirdeye_db'),connection_timeout=5); conn.close(); print('       Database connection verified.')"
if errorlevel 1 (
    echo [ERROR] Failed to connect to MySQL database defined in .env.
    echo         Ensure MySQL server is started and run SETUP.bat to initialize schema.
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)

REM Determine port
set "APP_PORT=5000"
for /f "tokens=1,* delims==" %%A in ('findstr /R "^THIRDEYE_PORT=" "%~dp0.env" 2^>nul') do (
    if not "%%B"=="" set "APP_PORT=%%B"
)
if not defined THIRDEYE_SECRET_KEY (
    for /f "tokens=1,* delims==" %%A in ('findstr /R "^THIRDEYE_SECRET_KEY=" "%~dp0.env" 2^>nul') do (
        if not "%%B"=="" set "THIRDEYE_SECRET_KEY=%%B"
    )
)

echo [3/4] Starting ThirdEye server on http://127.0.0.1:%APP_PORT%/ ...
REM Background poller waits until server HTTP port responds, then opens browser cleanly
start "" /B powershell -NoProfile -ExecutionPolicy Bypass -Command "for($i=0;$i -lt 45;$i++){try{$r=Invoke-WebRequest -Uri 'http://127.0.0.1:%APP_PORT%/login' -UseBasicParsing -TimeoutSec 2; if($r.StatusCode -eq 200){Start-Process 'http://127.0.0.1:%APP_PORT%/'; break}}catch{}; Start-Sleep -Milliseconds 700}"

echo [4/4] Application running! Press Ctrl+C in this window to stop the server.
echo.
"%RUN_PY%" -c "import os; from app import app; app.run(host=os.environ.get('THIRDEYE_HOST','127.0.0.1'), port=int(os.environ.get('THIRDEYE_PORT','%APP_PORT%')), debug=False, use_reloader=False)"
if errorlevel 1 (
    echo.
    echo [ERROR] Application exited unexpectedly. Inspect errors above.
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)
exit /b 0
