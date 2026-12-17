@echo off
REM ====================================================================
REM  PoseAssess one-click installer (Windows 10/11, 64-bit).
REM  Double-click this file inside the PoseAssess folder downloaded from
REM  GitHub. Needs internet for the first installation (about 2-4 GB).
REM  Options (from a console), e.g.:
REM     deploy\install_poseassess.bat -Gpu cpu -Models fast,medium
REM     deploy\install_poseassess.bat -Recreate
REM ====================================================================
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_poseassess.ps1" %*
set "CODE=%ERRORLEVEL%"
echo.
if not "%CODE%"=="0" echo Installation did not finish - see the messages above and install.log.
pause
exit /b %CODE%
