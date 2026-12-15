@echo off
rem Mencoba DwiNOS tanpa kamera: stylus = mouse, citra balok uji langsung dimuat.
rem Klik kanan permukaan 3D atau klik irisan untuk memindahkan stylus.
cd /d "%~dp0"
python dwinos\main.py --source mouse --dicom data\balok_uji\dicom
if errorlevel 1 pause
