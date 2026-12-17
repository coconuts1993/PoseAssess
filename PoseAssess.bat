@echo off
REM ====================================================================
REM  Start PoseAssess (installation made by deploy\install_poseassess.bat).
REM  For the portable bundle (python311\ + venv\) use run.bat instead.
REM ====================================================================
setlocal EnableExtensions
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
if not exist "%ROOT%\.venv\Scripts\python.exe" (
    echo [ERROR] PoseAssess is not installed in this folder yet.
    echo         Double-click deploy\install_poseassess.bat first.
    pause
    exit /b 1
)
REM The folder may have been moved or copied: point .venv at .tools\python again
REM (real folders only: /a:d-l skips uv's cpython-3.11-... junction, which keeps the old path).
for /f "delims=" %%D in ('dir /b /a:d-l "%ROOT%\.tools\python\cpython-3.11*" 2^>nul') do (
    if exist "%ROOT%\.tools\python\%%D\python.exe" "%ROOT%\.tools\python\%%D\python.exe" -I "%ROOT%\deploy\fix_venv.py"
)
cd /d "%ROOT%"
set "PYTHONPATH=%ROOT%"
set "MPLBACKEND=Agg"
echo Starting PoseAssess...
"%ROOT%\.venv\Scripts\python.exe" -m poseassess.gui
if errorlevel 1 (
    echo.
    echo [PoseAssess exited with an error - see the message above.]
    pause
)
endlocal
