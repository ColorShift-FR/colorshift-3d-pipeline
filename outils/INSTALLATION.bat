@echo off
setlocal
cd /d "%~dp0.."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\scripts\windows.ps1" -Action install
set "CS_EXIT=%ERRORLEVEL%"
echo Code de sortie: %CS_EXIT%
pause
exit /b %CS_EXIT%
