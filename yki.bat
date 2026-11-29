@echo off
rem Yer kontrol istasyonu arayuzu: "Video ac" ile dosya secin ya da "Kamera"ya basin.
rem Tuslar: bosluk duraklat, o video ac, r bastan, p ara ciktilar, f tam ekran, q cik
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (start "YKI" /min ".venv\Scripts\python.exe" scripts\gcs.py %*) else (start "YKI" /min python scripts\gcs.py %*)
