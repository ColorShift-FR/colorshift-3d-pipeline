@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Lancer INSTALLATION.bat avant ce nettoyage.
  pause
  exit /b 2
)
".venv\Scripts\python.exe" -u scripts\cs_3drealcar_cleanup.py --delete
set "CS_EXIT=%ERRORLEVEL%"
pause
exit /b %CS_EXIT%
