@echo off
chcp 65001 >nul
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" "%~dp0stereo_mocap.py" intrinsic --cam 1 --name cam2 --board charuco:7x5 --square 0.035 %*
pause
