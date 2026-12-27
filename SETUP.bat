@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ========================================================================
echo   ThirdEye - Forensic Investigation Platform : Windows Setup Wizard
echo ========================================================================
echo.

REM 1. Locate Conda or compatible system Python (never clobber Conda's own CONDA_EXE env var!)
set "THIRDEYE_CONDA="
if exist "%USERPROFILE%\anaconda3\Scripts\conda.exe" set "THIRDEYE_CONDA=%USERPROFILE%\anaconda3\Scripts\conda.exe"
if not defined THIRDEYE_CONDA if exist "%USERPROFILE%\miniconda3\Scripts\conda.exe" set "THIRDEYE_CONDA=%USERPROFILE%\miniconda3\Scripts\conda.exe"
if not defined THIRDEYE_CONDA (
    where conda.exe >nul 2>&1
    if !errorlevel!==0 (
        for /f "delims=" %%C in ('where conda.exe') do if not defined THIRDEYE_CONDA set "THIRDEYE_CONDA=%%C"
    )
)
if not defined THIRDEYE_CONDA if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" set "THIRDEYE_CONDA=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not defined THIRDEYE_CONDA if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" set "THIRDEYE_CONDA=%USERPROFILE%\miniconda3\condabin\conda.bat"

set "SYS_PY="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.11 --version >nul 2>&1
    if !errorlevel!==0 set "SYS_PY=py -3.11"
)
if not defined SYS_PY (
    where python >nul 2>&1
    if %errorlevel%==0 set "SYS_PY=python"
)

if not defined THIRDEYE_CONDA if not defined SYS_PY (
    echo [ERROR] Python 3.11 ^(64-bit^) or Anaconda/Miniconda was not found in PATH.
    echo         Install Python 3.11 from https://www.python.org/downloads/ and check "Add python.exe to PATH".
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)

echo [1/6] Checking Python runtime availability...
if defined SYS_PY (
    %SYS_PY% -c "import sys; v=sys.version_info; print(f'       System Python: {v.major}.{v.minor}.{v.micro}')"
)
if defined THIRDEYE_CONDA (
    echo        Conda detected: %THIRDEYE_CONDA%
)

REM 2. Create or reuse isolated environment in .venv
set "VENV_PY="
if exist "%~dp0.venv\Scripts\python.exe" set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not defined VENV_PY if exist "%~dp0.venv\python.exe" set "VENV_PY=%~dp0.venv\python.exe"
if not defined VENV_PY if exist "%~dp0venv\Scripts\python.exe" set "VENV_PY=%~dp0venv\Scripts\python.exe"

if not defined VENV_PY (
    echo [2/6] Creating isolated Python 3.11 environment in .venv ...
    if defined THIRDEYE_CONDA (
        call "%THIRDEYE_CONDA%" create -y --prefix "%~dp0.venv" -c conda-forge "python=3.11" dlib
        if exist "%~dp0.venv\python.exe" set "VENV_PY=%~dp0.venv\python.exe"
    )
    if not defined VENV_PY if defined SYS_PY (
        %SYS_PY% -m venv "%~dp0.venv"
        if exist "%~dp0.venv\Scripts\python.exe" set "VENV_PY=%~dp0.venv\Scripts\python.exe"
    )
    if not defined VENV_PY (
        echo [ERROR] Failed to create virtual environment in %~dp0.venv.
        if not defined THIRDEYE_NO_PAUSE pause
        exit /b 1
    )
) else (
    echo [2/6] Reusing existing virtual environment: %VENV_PY%
)

REM 3. Install / verify dependencies (retry with --no-cache-dir if local cache permissions block wheel access)
echo [3/6] Installing and verifying Python dependencies...
"%VENV_PY%" -m pip install --upgrade pip "setuptools<82" >nul 2>&1
"%VENV_PY%" -c "import torch" >nul 2>&1
if errorlevel 1 (
    echo       Installing CPU-only PyTorch 2.14.0 runtime...
    "%VENV_PY%" -m pip install --no-cache-dir "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
)
"%VENV_PY%" -m pip install --no-cache-dir -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo.
    echo [ERROR] Dependency installation failed.
    echo         Ensure Visual Studio C++ Build Tools or Conda ^(conda-forge dlib^) is available.
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)

REM 4. Configure .env safely
echo [4/6] Validating configuration file ^(.env^)...
if not exist "%~dp0.env" (
    if exist "%~dp0.env.example" (
        copy /Y "%~dp0.env.example" "%~dp0.env" >nul
        echo       Created .env from .env.example.
        "%VENV_PY%" -c "import secrets, pathlib; p=pathlib.Path('.env'); txt=p.read_text(encoding='utf-8'); txt=txt.replace('CHANGE_ME_TO_A_SECURE_RANDOM_SECRET', secrets.token_hex(32)); p.write_text(txt, encoding='utf-8')"
        echo       Generated cryptographically random THIRDEYE_SECRET_KEY.
        echo       [IMPORTANT] Set THIRDEYE_DB_PASSWORD inside .env if your MySQL account uses a password.
    ) else (
        echo [ERROR] Missing .env.example template!
        if not defined THIRDEYE_NO_PAUSE pause
        exit /b 1
    )
) else (
    echo       Found existing .env configuration ^(preserved untouched^).
)

REM 5. Check MySQL availability & initialize schema non-destructively
echo [5/6] Checking MySQL connectivity and initializing database safely...
"%VENV_PY%" -c "import mysql.connector; env={k.strip():v.strip().strip(chr(34)).strip(chr(39)) for l in open('.env', encoding='utf-8') if '=' in l and not l.strip().startswith('#') for k,v in [l.split('=',1)]}; host=env.get('THIRDEYE_DB_HOST','127.0.0.1'); port=int(env.get('THIRDEYE_DB_PORT','3306')); user=env.get('THIRDEYE_DB_USER','root'); pw=env.get('THIRDEYE_DB_PASSWORD',''); dbn=env.get('THIRDEYE_DB_NAME','thirdeye_db'); pw='' if pw=='CHANGE_ME' else pw; conn=mysql.connector.connect(host=host,port=port,user=user,password=pw,connection_timeout=5); cur=conn.cursor(); cur.execute(f'CREATE DATABASE IF NOT EXISTS `{dbn}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci'); conn.commit(); conn.close(); print(f'       MySQL OK -> Database `{dbn}` ready.')"
if errorlevel 1 (
    echo [ERROR] Could not connect to MySQL Server.
    echo         Verify MySQL 8.0 service is running and THIRDEYE_DB_* settings in .env are accurate.
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)

"%VENV_PY%" -c "from app import app, db; app.app_context().push(); db.create_all(); print('       SQLAlchemy schema verified.')"
if errorlevel 1 (
    echo [ERROR] Database schema verification failed!
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)
if exist "%~dp0scripts\migrate_db.py" (
    "%VENV_PY%" "%~dp0scripts\migrate_db.py"
)

REM 6. Verify required AI/ML model files and assets
echo [6/6] Verifying required AI model weights and studio assets...
"%VENV_PY%" -c "import os, sys; req=['model/sketch_to_face/cyclegan_model.pt','model/face_parsing/efficientnet_b0.onnx','model/face_reaging/face_reaging.onnx','static/sketch_parts','static/variation_assets_photo']; missing=[r for r in req if not os.path.exists(r)]; print('       Missing assets:', missing) if missing else print('       All required AI models and studio assets verified!'); sys.exit(1 if missing else 0)"
if errorlevel 1 (
    echo [WARNING] One or more model weight files were not found. Check model/ directory.
)

echo.
echo ========================================================================
echo   SETUP COMPLETE! Run RUN_PROJECT.bat to launch ThirdEye,
echo   or RUN_TESTS.bat to execute the automated test suite.
echo ========================================================================
if not defined THIRDEYE_NO_PAUSE pause
exit /b 0
