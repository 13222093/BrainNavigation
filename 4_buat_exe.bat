@echo off
rem Membuat DwiNOS_Uji.exe (lengkap) dan DwiNOS.exe (ringkas) di dwinos\dist\. Butuh 5-15 menit.
cd /d "%~dp0"
call dwinos\build_exe.bat
