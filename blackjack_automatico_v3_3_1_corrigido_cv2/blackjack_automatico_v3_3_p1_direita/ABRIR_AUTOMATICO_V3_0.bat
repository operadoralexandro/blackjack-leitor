@echo off
cd /d "%~dp0"
python hybrid_auto.py
if errorlevel 1 (
  echo.
  echo O programa nao abriu. Execute primeiro INSTALAR_LEITOR.bat
  pause
)
