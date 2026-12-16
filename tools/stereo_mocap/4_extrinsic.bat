@echo off
chcp 65001 >nul
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" "%~dp0stereo_mocap.py" extrinsic --cams 0 1 --names cam1 cam2 --board charuco:4x3 --square 0.055 %*
pause
