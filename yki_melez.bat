@echo off
rem Yer kontrol istasyonu, melez mod: bizim sistem + YOLO11n (ultralytics ve runs/yolo altinda egitilmis agirliklar gerekir).
rem Ekran karti varsa YOLO11n onu kullanir. Tuslar: bosluk duraklat, o video ac, r bastan, p ara ciktilar, f tam ekran, q cik
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (start "YKI melez" /min ".venv\Scripts\python.exe" scripts\gcs.py --hybrid %*) else (start "YKI melez" /min python scripts\gcs.py --hybrid %*)
