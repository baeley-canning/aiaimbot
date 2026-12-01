@echo off
rem One-click installer: creates %LOCALAPPDATA%\VisionLab\venv and installs everything (needs internet, ~6 GB).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" %*
pause
