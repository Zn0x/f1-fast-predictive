@echo off
title Race Engineer AI
cd /d "%~dp0"
call venv\Scripts\activate.bat
python -m src.race_engineer --overlay --llm %*
pause