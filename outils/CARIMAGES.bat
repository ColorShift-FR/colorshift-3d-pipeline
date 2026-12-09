@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Lancer INSTALLATION.bat.
  pause
  exit /b 2
)
".venv\Scripts\python.exe" -u scripts\cs_carimages.py --interactive
set "CS_EXIT=%ERRORLEVEL%"
pause
exit /b %CS_EXIT%
