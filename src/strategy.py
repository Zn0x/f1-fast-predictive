import pandas as pd
import xgboost as xgb

# Las mismas 13 columnas exactas que usó train.py (el orden importa para XGBoost)
FEATURES = [
    'CompoundHardness',
    'TyreLife',
    'TyreLifeSquared',
    'FutureTyreLife',
    'FutureTyreLifeSquared',
    'Stint',
    'FuelRemainingKg',
    'RaceProgress',
    'TrackTemp',
    'AirTemp',
    'ThermalStress',
    'Rolling3LapDelta',
    'StintDeltaSlope'
]

def load_trained_model(model_path: str = 'models/xgb_tyre_degradation_v2.json') -> xgb.XGBRegressor:
    """Carga el modelo XGBoost entrenado desde disco."""
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    return model

def predict_future_delta(model: xgb.XGBRegressor, telemetry_state: dict) -> float:
    """
    Recibe el estado actual del auto en pista y predice cuántos segundos
    por vuelta va a perder respecto al ritmo base dentro de 3 vueltas.
    """
    # Convertimos el diccionario en una tabla de 1 fila con las columnas ordenadas
    input_df = pd.DataFrame([telemetry_state])[FEATURES]
    prediction = model.predict(input_df)[0]
    return float(prediction)

def evaluate_pit_strategy(
    model: xgb.XGBRegressor,
    current_lap: int,
    total_laps: int,
    compound: str,
    tyre_life: int,
    stint: int,
    track_temp: float,
    air_temp: float,
    rolling_3lap_delta: float,
    stint_slope: float,
    pit_loss_seconds: float = 21.5,
    fuel_remaining_kg: float | None = None,
) -> dict:
    """
    Simula los próximos 6 giros comparando:
      Escenario A: Quedarse en pista con la goma gastada.
      Escenario B: Entrar a boxes ahora (perdiendo ~21.5s) y salir con goma nueva.
    """
    compound_map = {'SOFT': 1, 'MEDIUM': 2, 'HARD': 3}
    hardness = compound_map[compound.upper()]
    
    race_progress = current_lap / total_laps
    fuel_remaining = (
        float(fuel_remaining_kg)
        if fuel_remaining_kg is not None
        else 110.0 * max(0.0, 1.0 - race_progress)
    )

    # 1. Armamos el paquete de datos del estado actual
    state = {
        'CompoundHardness': hardness,
        'TyreLife': tyre_life,
        'TyreLifeSquared': tyre_life ** 2,
        'FutureTyreLife': tyre_life + 3,
        'FutureTyreLifeSquared': (tyre_life + 3) ** 2,
        'Stint': stint,
        'FuelRemainingKg': fuel_remaining,
        'RaceProgress': race_progress,
        'TrackTemp': track_temp,
        'AirTemp': air_temp,
        'ThermalStress': (track_temp * tyre_life) / hardness,
        'Rolling3LapDelta': rolling_3lap_delta,
        'StintDeltaSlope': stint_slope
    }

    # 2. Predicción del modelo: ritmo dentro de 3 vueltas si NO paramos
    predicted_delta_plus3 = predict_future_delta(model, state)

    # 3. Proyección a 6 vueltas: cuánto tiempo acumulado perdemos por desgaste vs parar
    # Estimamos una caída progresiva usando el delta actual y el predicho a +3 vueltas
    avg_stay_out_loss_per_lap = (rolling_3lap_delta + predicted_delta_plus3) / 2.0
    horizon_laps = min(6, total_laps - current_lap)
    stay_out_time_lost = avg_stay_out_loss_per_lap * horizon_laps

    # Si paramos ahora, pagamos el pit stop pero salimos con goma nueva (delta ~0.05s)
    box_now_time_lost = pit_loss_seconds + (0.05 * horizon_laps)

    # Decisión del ingeniero de pista
    laps_remaining = total_laps - current_lap
    if laps_remaining <= 5:
        call = "STAY OUT (Quedan muy pocas vueltas para recuperar un pit stop)"
    elif stay_out_time_lost > box_now_time_lost or predicted_delta_plus3 > 1.35:
        call = "BOX BOX (Degradación crítica: conviene parar ahora)"
    elif predicted_delta_plus3 > 0.85:
        call = "PIT WINDOW OPEN (Preparar parada en las próximas 1-2 vueltas)"
    else:
        call = "STAY OUT (Ritmo estable, seguí empujando)"

    return {
        'Lap': f"{current_lap}/{total_laps}",
        'Tyre': f"{compound} ({tyre_life} vueltas)",
        'CurrentDelta': round(rolling_3lap_delta, 3),
        'PredictedDelta_Plus3': round(predicted_delta_plus3, 3),
        'Decision': call
    }

# --- Prueba de simulación en consola ---
if __name__ == '__main__':
    xgb_model = load_trained_model()

    print("=== SIMULACIÓN 1: Neumático Medio joven en buena temperatura ===")
    res1 = evaluate_pit_strategy(
        model=xgb_model,
        current_lap=10,
        total_laps=53,
        compound='MEDIUM',
        tyre_life=10,
        stint=1,
        track_temp=34.0,
        air_temp=24.0,
        rolling_3lap_delta=0.25,
        stint_slope=0.02
    )
    for k, v in res1.items():
        print(f"  {k}: {v}")

    print("\n=== SIMULACIÓN 2: Neumático Blando al límite con asfalto caliente ===")
    res2 = evaluate_pit_strategy(
        model=xgb_model,
        current_lap=22,
        total_laps=53,
        compound='SOFT',
        tyre_life=19,
        stint=1,
        track_temp=44.0,
        air_temp=29.0,
        rolling_3lap_delta=1.15,
        stint_slope=0.14
    )
    for k, v in res2.items():
        print(f"  {k}: {v}")