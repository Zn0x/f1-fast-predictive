@echo off
echo Iniciando FastAPI Race Engineer...
start "FastAPI Server" cmd /k "venv\Scripts\activate && uvicorn src.api:app --reload"
timeout /t 3 /nobreak > nul

echo Iniciando Puente Telemetria LMU...
start "LMU Telemetry Bridge" cmd /k "venv\Scripts\activate && python src/crewchief_bridge.py"