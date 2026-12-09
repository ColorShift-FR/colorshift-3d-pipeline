@echo off
setlocal
cd /d "%~dp0.."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\scripts\bootstrap.ps1" -Action prepare3d
set "CS_EXIT=%ERRORLEVEL%"
pause
exit /b %CS_EXIT%
