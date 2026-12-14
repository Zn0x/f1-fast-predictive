from src.fuelcalculator import calculate_fuel_strategy, calculate_trimmed_lap_average
from collections import deque
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

# Reutilizamos el modelo y la lógica de decisión que armamos en el Sprint 1
from src.strategy import load_trained_model, evaluate_pit_strategy

app = FastAPI(title="F1 Predictive Race Engineer API", version="2.1")

# Cargamos el modelo XGBoost una sola vez al iniciar el servidor (para latencia < 5ms)
model = load_trained_model()

# --- Esquema de datos que va a enviar Crew Chief cada vez que cruzás la meta ---
class LapTelemetry(BaseModel):
    lap_number: int
    total_laps: int
    lap_time_seconds: float
    compound: str          # 'SOFT', 'MEDIUM', 'HARD'
    tyre_life: int
    stint: int
    track_temp: float
    air_temp: float
    fuel_remaining_kg: float | None = None
    trim_n: int = 1

# --- Memoria en vivo de la sesión actual ---
class RaceSessionState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.current_stint = 1
        self.raw_lap_times = []                     # Vueltas limpias para promedio recortado
        self.corrected_lap_times = []               # Historial para calcular el ritmo base real del piloto
        self.stint_deltas = deque(maxlen=3)         # Últimos 3 deltas del stint actual para Rolling3LapDelta
        self.stint_rolling_deltas = deque(maxlen=3) # Últimos 3 Rolling3LapDelta para StintDeltaSlope (diff(2))

session_state = RaceSessionState()

@app.get("/pace-summary")
def get_pace_summary(trim_n: int = 1):
    """Devuelve el promedio recortado de tiempos de vuelta (eliminando las N más rápidas y N más lentas)."""
    return calculate_trimmed_lap_average(session_state.raw_lap_times, trim_n=trim_n)

@app.get("/fuel-plan")
def get_fuel_plan(
    avg_lap_time: float,
    fuel_per_lap: float,
    race_minutes: int = 45,
    qualy_push_laps: int = 3,
    tank_capacity: float = 100.0,
):
    return calculate_fuel_strategy(
        avg_lap_time_sec=avg_lap_time,
        fuel_per_lap_liters=fuel_per_lap,
        race_minutes=race_minutes,
        qualy_push_laps=qualy_push_laps,
        tank_capacity_liters=tank_capacity,
    )

@app.post("/reset")
def reset_session():
    """Reinicia la memoria cuando empezás una carrera nueva o cambiás de circuito."""
    session_state.reset()
    return {"status": "ok", "message": "Memoria de sesión reiniciada"}

@app.post("/lap")
def process_lap(data: LapTelemetry):
    """Recibe una vuelta completada desde el simulador y devuelve la recomendación de boxes."""
    # 1. Si entraste a boxes (cambió el número de stint), limpiamos el historial del stint anterior
    if data.stint != session_state.current_stint:
        session_state.current_stint = data.stint
        session_state.stint_deltas.clear()
        session_state.stint_rolling_deltas.clear()

    # 2. Estimar combustible si el simulador no lo manda explícito y corregir tiempo de vuelta
    race_progress = data.lap_number / data.total_laps
    fuel_kg = data.fuel_remaining_kg if data.fuel_remaining_kg is not None else 110.0 * max(0.0, 1.0 - race_progress)
    fuel_burned = max(0.0, 110.0 - fuel_kg)
    fuel_corrected_time = data.lap_time_seconds + (fuel_burned * 0.033)

    # 3. Actualizar el ritmo base del piloto en esta pista (Percentil 10 de vueltas válidas)
    # Descartamos la vuelta 1 (largada desde parado) para no ensuciar el ritmo base
    if data.lap_number > 1:
        session_state.raw_lap_times.append(data.lap_time_seconds)
        session_state.corrected_lap_times.append(fuel_corrected_time)

    if len(session_state.corrected_lap_times) > 0:
        base_pace = float(np.percentile(session_state.corrected_lap_times, 10))
    else:
        base_pace = fuel_corrected_time

    # 4. Calcular Delta actual, Rolling3LapDelta y pendiente del stint en vivo (paridad con features.py)
    current_delta = fuel_corrected_time - base_pace
    session_state.stint_deltas.append(current_delta)

    rolling_3lap_delta = float(np.mean(session_state.stint_deltas))
    session_state.stint_rolling_deltas.append(rolling_3lap_delta)

    if len(session_state.stint_rolling_deltas) >= 3:
        stint_slope = float(session_state.stint_rolling_deltas[-1] - session_state.stint_rolling_deltas[-3])
    else:
        stint_slope = 0.0

    # 5. Consultar al motor XGBoost + Estrategia
    decision_report = evaluate_pit_strategy(
        model=model,
        current_lap=data.lap_number,
        total_laps=data.total_laps,
        compound=data.compound,
        tyre_life=data.tyre_life,
        stint=data.stint,
        track_temp=data.track_temp,
        air_temp=data.air_temp,
        rolling_3lap_delta=rolling_3lap_delta,
        stint_slope=stint_slope,
        fuel_remaining_kg=fuel_kg,
    )

    trimmed_pace = calculate_trimmed_lap_average(session_state.raw_lap_times, trim_n=data.trim_n)

    return {
        "base_pace_seconds": round(base_pace, 3),
        "trimmed_avg_lap_time": trimmed_pace["average_lap_time"],
        "trimmed_pace_info": trimmed_pace,
        "current_delta": round(current_delta, 3),
        "strategy": decision_report
    }