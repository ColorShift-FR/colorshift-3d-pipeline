@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Lancer INSTALLATION.bat avant cet inventaire.
  pause
  exit /b 2
)
".venv\Scripts\python.exe" -u scripts\cs_3drealcar_inventory.py
set "CS_EXIT=%ERRORLEVEL%"
pause
exit /b %CS_EXIT%
