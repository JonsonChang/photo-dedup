@echo off
cd /d "%~dp0"
uv sync
if errorlevel 1 (
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m photo_dedup
