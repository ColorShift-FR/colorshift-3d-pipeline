@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement ColorShift absent. Installer le moteur avant Mobile.
  pause
  exit /b 2
)
echo ColorShift Mobile - serveur prive independant de l'entrainement.
".venv\Scripts\python.exe" -u "moteur\mobile\launcher.py"
if errorlevel 1 pause
