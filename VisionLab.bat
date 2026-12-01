@echo off
rem One-click launcher for VisionLab.
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\VisionLab\venv"
if not exist "%VENV%\Scripts\pythonw.exe" (
    echo VisionLab is not installed yet. Running the installer first...
    call "%~dp0install.bat"
)
start "" "%VENV%\Scripts\pythonw.exe" -m visionlab
