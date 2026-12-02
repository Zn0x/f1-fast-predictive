@echo off
echo Iniciando Broker MQTT (amqtt)...
start "MQTT Broker" cmd /k "venv\Scripts\activate && amqtt"
timeout /t 2 /nobreak > nul

echo Iniciando FastAPI Race Engineer...
start "FastAPI Server" cmd /k "venv\Scripts\activate && uvicorn src.api:app --reload"
timeout /t 3 /nobreak > nul

echo Iniciando Puente Crew Chief...
start "Crew Chief Bridge" cmd /k "venv\Scripts\activate && python src/crewchief_bridge.py"