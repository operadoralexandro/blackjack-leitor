@echo off
title Instalador Blackjack Automatico v3.0
cd /d "%~dp0"
echo Instalando os componentes do leitor de video...
py -3 -m pip install --upgrade -r requirements-vision.txt
if errorlevel 1 (
  echo.
  echo A instalacao falhou. Confira sua internet e a instalacao do Python.
  pause
  exit /b 1
)
echo.
echo Instalacao concluida.
pause
