@echo off
title Race Engineer AI (Voz + Overlays + Dashboard)
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo.
echo   Mover overlays:       Ctrl + Alt + M (desbloquear / bloquear y guardar)
echo   Dashboard post-tanda: http://127.0.0.1:8000/dashboard
echo   Exportar CSV / Excel: http://127.0.0.1:8000/export/xlsx
echo.
python -m src.race_engineer --overlay %*
pause
