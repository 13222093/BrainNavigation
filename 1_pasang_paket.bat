@echo off
rem Pasang semua paket Python untuk DwiNOS dan tracking_b. Sekali saja per komputer, perlu internet.
cd /d "%~dp0"
python --version || (echo Python belum terpasang atau belum masuk PATH. Lihat CARA_PAKAI.md bagian 2. & pause & exit /b 1)
python -m pip install --upgrade pip
python -m pip install -r dwinos\requirements.txt pyserial pygrabber || goto :gagal
echo.
echo Selesai. Sekarang jalankan 2_jalankan_dwinos.bat
pause
exit /b 0

:gagal
echo GAGAL memasang paket. Baca pesan di atas.
pause
exit /b 1
