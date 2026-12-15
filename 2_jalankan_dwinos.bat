@echo off
rem Menjalankan DwiNOS dengan stylus asli (kamera stereo lewat tracking_b).
rem Tambahan opsi bisa diketik setelah nama file, misal: 2_jalankan_dwinos.bat --dicom data\balok_uji\dicom
cd /d "%~dp0"
python dwinos\main.py %*
if errorlevel 1 pause
