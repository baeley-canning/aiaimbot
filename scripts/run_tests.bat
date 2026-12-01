@echo off
rem Fast unit/integration tests (no GPU or downloads). Add --gpu to also run the GPU end-to-end tests.
cd /d "%~dp0.."
set "VENV=%LOCALAPPDATA%\VisionLab\venv"
if "%1"=="--gpu" (
    "%VENV%\Scripts\python.exe" -m pytest tests -m "gpu or not gpu" %2 %3
) else (
    "%VENV%\Scripts\python.exe" -m pytest tests -m "not gpu and not slow" %*
)
pause
