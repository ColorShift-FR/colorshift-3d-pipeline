@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Lancer INSTALLATION.bat avant ce nettoyage.
  pause
  exit /b 2
)
echo ATTENTION : nettoyage historique destructif, inutile pour V4 autonome.
set "CS_CONFIRM="
set /p "CS_CONFIRM=Ecrire SUPPRIMER pour continuer : "
if /i not "%CS_CONFIRM%"=="SUPPRIMER" exit /b 2
".venv\Scripts\python.exe" -u scripts\cs_3drealcar_cleanup.py --delete
set "CS_EXIT=%ERRORLEVEL%"
pause
exit /b %CS_EXIT%
