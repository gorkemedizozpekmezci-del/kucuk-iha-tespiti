@echo off
rem Demo: dosya secme penceresi acilir, secilen video canli islenir.
rem Tuslar: bosluk duraklat, p paneller, o baska dosya, r bastan, f tam ekran, q cik
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set PY=.venv\Scripts\python.exe) else (set PY=python)
%PY% scripts\demo.py %*
if errorlevel 1 pause
