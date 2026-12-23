@echo off
rem Membuat dua executable DwiNOS (Windows). Jalankan dari folder ini (klik ganda).
rem   dist\DwiNOS_Uji\DwiNOS_Uji.exe  lengkap, dengan alat uji (tab Pengujian, sumber uji)
rem   dist\DwiNOS\DwiNOS.exe          versi ringkas untuk dipakai, tanpa alat uji
rem Salin seluruh folder dist\<nama>, bukan hanya .exe-nya.
cd /d "%~dp0"

rem Lingkungan Python sendiri di build\env: paket lain di komputer ini (torch, tensorflow, ...) tidak ikut
rem terbungkus. Tanpa ini hasilnya bisa beberapa GB dan jauh lebih lama.
set PY=build\env\Scripts\python.exe
echo [1/4] Menyiapkan lingkungan dan memasang paket...
if not exist %PY% python -m venv build\env || goto :fail
%PY% -m pip install -r requirements.txt pygrabber pyinstaller || goto :fail

echo [2/4] Menjalankan pengujian...
%PY% -m pytest -q || echo Pengujian gagal: periksa pesan di atas. Executable tetap dibuat.

echo [3/4] Membuat DwiNOS_Uji (lengkap)...
set DWINOS_BUILD=uji
%PY% -m PyInstaller --noconfirm --clean DwiNOS.spec || goto :fail

echo [4/4] Membuat DwiNOS (ringkas)...
set DWINOS_BUILD=lean
%PY% -m PyInstaller --noconfirm --clean DwiNOS.spec || goto :fail

echo.
echo Selesai:
echo   %~dp0dist\DwiNOS_Uji\DwiNOS_Uji.exe
echo   %~dp0dist\DwiNOS\DwiNOS.exe
echo tracking_b tidak dimasukkan ke exe; DwiNOS mencarinya di folder Neuronav product\tracking_b.
pause
exit /b 0

:fail
echo GAGAL. Lihat pesan di atas.
pause
exit /b 1
