@echo off
cd /d "%~dp0"
python hybrid_auto.py
if errorlevel 1 pause
