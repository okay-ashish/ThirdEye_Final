@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ========================================================================
echo   ThirdEye - Automated Regression ^& Security Test Runner
echo ========================================================================
echo.

set "TEST_PY="
if defined THIRDEYE_PYTHON if exist "%THIRDEYE_PYTHON%" set "TEST_PY=%THIRDEYE_PYTHON%"
if not defined TEST_PY if exist "%~dp0.venv\Scripts\python.exe" set "TEST_PY=%~dp0.venv\Scripts\python.exe"
if not defined TEST_PY if exist "%~dp0.venv\python.exe" set "TEST_PY=%~dp0.venv\python.exe"
if not defined TEST_PY if exist "%~dp0venv\Scripts\python.exe" set "TEST_PY=%~dp0venv\Scripts\python.exe"
if not defined TEST_PY if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "TEST_PY=%CONDA_PREFIX%\python.exe"
if not defined TEST_PY if exist "%USERPROFILE%\anaconda3\envs\ThirdEye311\python.exe" set "TEST_PY=%USERPROFILE%\anaconda3\envs\ThirdEye311\python.exe"
if not defined TEST_PY (
    where python >nul 2>&1
    if %errorlevel%==0 set "TEST_PY=python"
)

if not defined TEST_PY (
    echo [ERROR] No valid Python environment found. Run SETUP.bat first.
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)

echo Using Python: %TEST_PY%
echo Note: All tests execute against isolated in-memory SQLite + temp directories.
echo       Live MySQL production data is never modified.
echo.

echo [1/2] Running database isolation self-check...
"%TEST_PY%" scripts\run_isolated_tests.py
if errorlevel 1 (
    echo [FAIL] Isolation self-check failed!
    if not defined THIRDEYE_NO_PAUSE pause
    exit /b 1
)

echo.
echo [2/2] Running full pytest suite across Phases 2 through 7...
"%TEST_PY%" -m pytest -v ^
    test_phase2_complaint_models.py ^
    test_phase3_complaints.py ^
    test_phase4_suspect_description_panel.py ^
    test_phase4_workflow.py ^
    test_phase5_1_biometric_case_binding.py ^
    test_phase5_forensic_artifacts.py ^
    test_phase6_1_csrf_security.py ^
    test_phase6_2_config_security.py ^
    test_phase6_security_reliability.py ^
    test_phase7_corrections_e2e.py
set "PYTEST_RC=%errorlevel%"

echo.
if %PYTEST_RC%==0 (
    echo ========================================================================
    echo   ALL AUTOMATED TESTS PASSED SUCCESSFULLY!
    echo ========================================================================
) else (
    echo ========================================================================
    echo   SOME TESTS FAILED ^(exit code: %PYTEST_RC%^). Review output above.
    echo ========================================================================
)
if not defined THIRDEYE_NO_PAUSE pause
exit /b %PYTEST_RC%
