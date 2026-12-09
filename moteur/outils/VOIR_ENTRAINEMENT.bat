@echo off
setlocal
if not exist "%~dp0..\local\apprentissage\index.html" (
  echo Aucun apercu disponible. Lancer ENTRAINER.bat depuis la racine.
  pause
  exit /b 2
)
start "" "%~dp0..\local\apprentissage\index.html"
