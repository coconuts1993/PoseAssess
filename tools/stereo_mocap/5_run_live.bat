@echo off
chcp 65001 >nul
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" "%~dp0stereo_mocap.py" run --cams 0 1 --device dml %*
pause
