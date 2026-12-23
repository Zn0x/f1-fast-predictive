from __future__ import annotations

from collections import deque
import os
import threading
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, Response
import numpy as np
from pydantic import BaseModel, Field

from src.dashboard import render_dashboard_html
from src.database import DEFAULT_DB_PATH, TelemetryDB
from src.export_data import (
    export_minisectors_csv_bytes,
    export_to_csv_bytes,
    export_to_xlsx_bytes,
)
from src.fuelcalculator import (
    calculate_clean_fuel_consumption,
    calculate_fuel_strategy,
    calculate_trimmed_lap_average,
    kg_to_liters,
    liters_to_kg,
)
from src.setup_advisor import generate_setup_advice
from src.strategy import evaluate_pit_strategy, load_trained_model

app = FastAPI(title="F1 Predictive Race Engineer API", version="2.2")

# Cargamos el modelo XGBoost una sola vez al iniciar el servidor (para latencia < 5ms)
model = load_trained_model()

# Base de datos SQLite local (sobreescribible por env var TELEMETRY_DB_PATH o set_database)
_db_path = os.environ.get("TELEMETRY_DB_PATH", str(DEFAULT_DB_PATH))
telemetry_db = TelemetryDB(_db_path)

# Lock reentrante para proteger session_state y operaciones concurrentes desde FastAPI threadpool
session_lock = threading.RLock()


def set_database(db: TelemetryDB) -> None:
    """Permite inyectar una instancia de TelemetryDB (útil en tests aislados)."""
    global telemetry_db
    with session_lock:
        old_db = telemetry_db
        telemetry_db = db
        session_state.reset()
        if old_db is not None and old_db is not db:
            try:
                old_db.close()
            except Exception:
                pass


# --- Esquemas Pydantic con validaciones estrictas ---
class ResetRequest(BaseModel):
    sim: str = "F1"
    track_name: str = "Unknown"
    car_name: str = "Unknown"
    compound: str | None = None
    track_temp: float | None = None


class LapTelemetry(BaseModel):
    lap_number: int = Field(..., ge=1)
    total_laps: int = Field(..., ge=1)
    lap_time_seconds: float = Field(..., gt=0.0)
    compound: str = Field(default="MEDIUM", min_length=1)
    tyre_life: int = Field(..., ge=0)
    stint: int = Field(..., ge=1)
    track_temp: float = Field(..., ge=-20.0, le=100.0)
    air_temp: float = Field(..., ge=-30.0, le=70.0)
    fuel_remaining_kg: float | None = Field(default=None, ge=0.0)
    fuel_remaining_liters: float | None = Field(default=None, ge=0.0)
    initial_fuel_kg: float | None = Field(default=None, gt=0.0)
    pit_loss_seconds: float = Field(default=21.5, ge=5.0, le=60.0)
    trim_n: int = Field(default=1, ge=0, le=10)

    # Metadatos de sesión y sectores para SQLite + análisis de delta
    sim: str = "F1"
    track_name: str = "Unknown"
    car_name: str = "Unknown"
    s1_seconds: float | None = Field(default=None, gt=0.0)
    s2_seconds: float | None = Field(default=None, gt=0.0)
    s3_seconds: float | None = Field(default=None, gt=0.0)
    fuel_used_liters: float | None = Field(default=None, ge=0.0)
    tyre_wear_avg: float | None = Field(default=None, ge=0.0, le=100.0)
    fl_wear_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    fr_wear_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    rl_wear_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    rr_wear_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    fl_temp_c: float | None = Field(default=None, ge=-20.0, le=250.0)
    fr_temp_c: float | None = Field(default=None, ge=-20.0, le=250.0)
    rl_temp_c: float | None = Field(default=None, ge=-20.0, le=250.0)
    rr_temp_c: float | None = Field(default=None, ge=-20.0, le=250.0)
    coasting_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    full_throttle_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    max_brake_temp_c: float | None = Field(default=None, ge=-20.0, le=1600.0)
    track_wetness: float | None = Field(default=None, ge=0.0, le=1.0)
    rain_intensity: float | None = Field(default=None, ge=0.0, le=1.0)
    wear_laps_remaining: float | None = Field(default=None, ge=0.0)
    gap_ahead: float | None = Field(default=None, ge=0.0)
    gap_behind: float | None = Field(default=None, ge=0.0)
    is_valid: bool = True
    is_in_lap: bool = False
    is_out_lap: bool = False
    is_fcy_sc: bool = False
    minisectors: list[dict[str, Any]] | None = None


# --- Memoria en vivo de la sesión actual ---
class RaceSessionState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.current_stint: int = 1
        self.raw_lap_times: list[float] = []
        self.corrected_lap_times: list[float] = []
        self.stint_deltas: deque[float] = deque(maxlen=3)
        self.stint_rolling_deltas: deque[float] = deque(maxlen=3)
        self.stint_slopes: deque[float] = deque(maxlen=2)
        self.initial_fuel_kg: float | None = None
        self.last_fuel_liters: float | None = None
        self.fuel_lap_records: list[dict[str, Any]] = []
        self.db_session_id: int | None = None
        self.track_name: str | None = None
        self.car_name: str | None = None


session_state = RaceSessionState()


@app.get("/health")
def health_check():
    """Healthcheck para verificar que Uvicorn, XGBoost y SQLite estén listos."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "db_path": str(telemetry_db.db_path),
    }


@app.get("/sessions")
def list_recorded_sessions(limit: int = Query(default=100, ge=1, le=500)):
    """Lista las sesiones almacenadas en SQLite con conteo de vueltas y mejor tiempo."""
    with session_lock:
        return {"sessions": telemetry_db.list_sessions(limit=limit)}


@app.get("/dashboard", response_class=HTMLResponse)
def get_dashboard_page():
    """Sirve el dashboard web post-tanda sobre data/telemetry.db."""
    return HTMLResponse(content=render_dashboard_html())


@app.get("/dashboard/data")
def get_dashboard_data(
    session_id: int | None = Query(default=None, ge=1),
    track_name: str | None = None,
    car_name: str | None = None,
    session_mode: str = Query(default="RACE"),
):
    """Devuelve sesiones, vueltas, deltas por sector y setup recomendado para el dashboard."""
    with session_lock:
        sessions = telemetry_db.list_sessions(limit=100)
        selected_session = None
        if session_id is not None:
            selected_session = next((s for s in sessions if s["session_id"] == session_id), None)
        elif sessions:
            selected_session = sessions[0]

        sel_track = track_name or (selected_session["track_name"] if selected_session else "Unknown")
        sel_car = car_name or (selected_session["car_name"] if selected_session else None)
        sel_sid = selected_session["session_id"] if (selected_session and track_name is None) else session_id

        laps = telemetry_db.get_laps_export_rows(
            track_name=sel_track if sel_sid is None and sel_track != "Unknown" else None,
            car_name=sel_car if sel_sid is None else None,
            session_id=sel_sid,
        )
        setup_summary = telemetry_db.get_setup_telemetry_summary(
            track_name=sel_track,
            car_name=sel_car,
            session_id=sel_sid,
        )
        setup_advice = generate_setup_advice(
            track_name=sel_track,
            car_name=sel_car,
            wear_by_wheel=setup_summary["wear_by_wheel"],
            temp_by_wheel=setup_summary["temp_by_wheel"],
            fuel_used_per_lap_l=setup_summary["avg_fuel_used_l"],
            sector_deltas=setup_summary["sector_deltas"],
            laps_analyzed=setup_summary["laps_analyzed"],
            session_mode=session_mode,
        )
        minisector_summary = telemetry_db.get_minisector_summary(
            track_name=sel_track,
            car_name=sel_car,
            session_id=sel_sid,
        )
        return {
            "sessions": sessions,
            "selected_session_id": sel_sid,
            "selected_track": sel_track,
            "selected_car": sel_car,
            "laps": laps,
            "sector_deltas": setup_summary["sector_deltas"],
            "setup_advice": setup_advice,
            "minisector_summary": minisector_summary,
        }


@app.get("/minisectors/{track_name}")
def get_minisector_deltas(
    track_name: str,
    car_name: str | None = None,
    session_id: int | None = Query(default=None, ge=1),
):
    """Devuelve el desglose por tramo/curva (mini-sectores) contra tu PB y contra el rival de adelante."""
    with session_lock:
        return telemetry_db.get_minisector_summary(
            track_name=track_name,
            car_name=car_name,
            session_id=session_id,
        )


@app.get("/export/minisectors-csv")
def download_minisectors_csv_export(
    track_name: str | None = None,
    car_name: str | None = None,
    session_id: int | None = Query(default=None, ge=1),
):
    """Descarga los mini-sectores (tramos/curvas) en formato CSV para SQL / Power BI / Looker Studio."""
    with session_lock:
        payload = export_minisectors_csv_bytes(
            telemetry_db,
            track_name=track_name,
            car_name=car_name,
            session_id=session_id,
        )
    return Response(
        content=payload,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="telemetry_minisectors.csv"'},
    )


@app.get("/export/csv")
def download_csv_export(
    track_name: str | None = None,
    car_name: str | None = None,
    session_id: int | None = Query(default=None, ge=1),
    valid_only: bool = False,
):
    """Descarga las vueltas y deltas enriquecidos en formato CSV (UTF-8 BOM) para SQL / Power BI / Looker Studio."""
    with session_lock:
        payload = export_to_csv_bytes(
            telemetry_db,
            track_name=track_name,
            car_name=car_name,
            session_id=session_id,
            valid_only=valid_only,
        )
    return Response(
        content=payload,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="telemetry_laps.csv"'},
    )


@app.get("/export/xlsx")
def download_xlsx_export(
    track_name: str | None = None,
    car_name: str | None = None,
    session_id: int | None = Query(default=None, ge=1),
    valid_only: bool = False,
):
    """Descarga un libro Excel (.xlsx) con 3 hojas (Laps_Fact, Sessions_Dim, Track_Car_Summary) para Power BI / Looker Studio."""
    with session_lock:
        payload = export_to_xlsx_bytes(
            telemetry_db,
            track_name=track_name,
            car_name=car_name,
            session_id=session_id,
            valid_only=valid_only,
        )
    return Response(
        content=payload,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="telemetry_report.xlsx"'},
    )


@app.get("/pace-summary")
def get_pace_summary(trim_n: int = Query(default=1, ge=0, le=10)):
    """Devuelve el promedio recortado de tiempos de vuelta y el consumo limpio móvil."""
    with session_lock:
        pace = calculate_trimmed_lap_average(session_state.raw_lap_times, trim_n=trim_n)
        fuel = calculate_clean_fuel_consumption(session_state.fuel_lap_records)
    return {**pace, "fuel_consumption": fuel}


@app.get("/fuel-plan")
def get_fuel_plan(
    avg_lap_time: float = Query(..., gt=0.0),
    fuel_per_lap: float = Query(..., gt=0.0),
    race_minutes: int = Query(default=45, ge=1),
    qualy_push_laps: int = Query(default=3, ge=1),
    tank_capacity: float = Query(default=100.0, gt=0.0),
    total_laps: int | None = Query(default=None, ge=1),
    formation_lap: bool = True,
    safety_margin_laps: float = Query(default=1.0, ge=0.0, le=10.0),
    leader_pace_factor: float = Query(default=1.0, ge=0.85, le=1.05),
    pit_loss_seconds: float = Query(default=25.0, ge=5.0, le=90.0),
):
    return calculate_fuel_strategy(
        avg_lap_time_sec=avg_lap_time,
        fuel_per_lap_liters=fuel_per_lap,
        race_minutes=race_minutes,
        qualy_push_laps=qualy_push_laps,
        tank_capacity_liters=tank_capacity,
        total_laps=total_laps,
        formation_lap=formation_lap,
        safety_margin_laps=safety_margin_laps,
        leader_pace_factor=leader_pace_factor,
        pit_loss_seconds=pit_loss_seconds,
    )


@app.get("/delta/{track_name}")
def get_sector_deltas(
    track_name: str,
    car_name: str | None = None,
    s1: float | None = Query(default=None, gt=0.0),
    s2: float | None = Query(default=None, gt=0.0),
    s3: float | None = Query(default=None, gt=0.0),
    lap_time: float | None = Query(default=None, gt=0.0),
):
    """
    Devuelve PB, mejor vuelta teórica (best_s1 + best_s2 + best_s3) y deltas por sector
    para un circuito (y auto opcional). Si se pasan s1/s2/s3 por query param, calcula
    el delta en vivo contra los mejores sectores históricos.
    """
    with session_lock:
        return telemetry_db.compute_sector_deltas(
            track_name=track_name,
            car_name=car_name,
            s1_s=s1,
            s2_s=s2,
            s3_s=s3,
            lap_time_s=lap_time,
        )


@app.get("/setup-advice/{track_name}")
def get_setup_advice(
    track_name: str,
    car_name: str | None = None,
    session_mode: str = Query(default="RACE"),
    current_session_only: bool = False,
    fuel_margin_laps: float | None = Query(default=None, ge=0.0),
    can_save_a_stop: bool = False,
):
    """
    Analiza desgaste/temperatura por rueda, consumo y delta por sector desde SQLite (o sesión activa)
    y devuelve recomendaciones de Electrónica (TC, ABS, Brake Bias, Engine Map) y Aerodinámica (Ala)
    para QUALY o RACE.
    """
    with session_lock:
        sid = session_state.db_session_id if current_session_only else None
        summary = telemetry_db.get_setup_telemetry_summary(
            track_name=track_name,
            car_name=car_name,
            session_id=sid,
        )
        fuel_rate = summary["avg_fuel_used_l"]
        if fuel_rate is None and session_state.fuel_lap_records:
            live_fuel = calculate_clean_fuel_consumption(session_state.fuel_lap_records)
            fuel_rate = live_fuel["fuel_per_lap_liters"]

    return generate_setup_advice(
        track_name=track_name,
        car_name=car_name or summary["car_name"],
        wear_by_wheel=summary["wear_by_wheel"],
        temp_by_wheel=summary["temp_by_wheel"],
        fuel_used_per_lap_l=fuel_rate,
        fuel_margin_laps=fuel_margin_laps,
        can_save_a_stop=can_save_a_stop,
        sector_deltas=summary["sector_deltas"],
        laps_analyzed=summary["laps_analyzed"],
        session_mode=session_mode,
    )


@app.post("/reset")
def reset_session(req: ResetRequest | None = None):
    """Reinicia la memoria en vivo cuando empezás una carrera nueva o cambiás de circuito."""
    with session_lock:
        session_state.reset()
        if req is not None:
            session_state.db_session_id = telemetry_db.create_session(
                sim=req.sim,
                track_name=req.track_name,
                car_name=req.car_name,
                compound=req.compound,
                track_temp=req.track_temp,
            )
            session_state.track_name = req.track_name
            session_state.car_name = req.car_name
    return {
        "status": "ok",
        "message": "Memoria de sesión reiniciada",
        "session_id": session_state.db_session_id,
    }


def _resolve_fuel_state(data: LapTelemetry, race_progress: float) -> tuple[float, float | None, float]:
    """
    Resuelve combustible en kg y litros sin mezclar unidades ni inventar combustible quemado
    cuando el auto larga con menos de 110 kg.
    Retorna: (fuel_kg, fuel_liters_or_none, fuel_burned_kg)
    """
    if data.fuel_remaining_liters is not None:
        fuel_liters: float | None = float(data.fuel_remaining_liters)
        fuel_kg = liters_to_kg(fuel_liters)
        has_real_fuel = True
    elif data.fuel_remaining_kg is not None:
        fuel_kg = float(data.fuel_remaining_kg)
        fuel_liters = kg_to_liters(fuel_kg)
        has_real_fuel = True
    else:
        fuel_kg = 110.0 * max(0.0, 1.0 - race_progress)
        fuel_liters = None
        has_real_fuel = False

    if data.initial_fuel_kg is not None:
        session_state.initial_fuel_kg = float(data.initial_fuel_kg)
    elif session_state.initial_fuel_kg is None:
        session_state.initial_fuel_kg = fuel_kg if has_real_fuel else 110.0
    elif has_real_fuel and fuel_kg > session_state.initial_fuel_kg + 1.0:
        # Recarga en boxes: actualizar referencia de tanque inicial del stint
        session_state.initial_fuel_kg = fuel_kg

    fuel_burned_kg = max(0.0, session_state.initial_fuel_kg - fuel_kg)
    return fuel_kg, fuel_liters, fuel_burned_kg


@app.post("/lap")
def process_lap(data: LapTelemetry):
    """Recibe una vuelta completada, la persiste en SQLite y devuelve estrategia + deltas por sector."""
    with session_lock:
        # 1. Cambio de stint -> limpiar historial del stint anterior
        if data.stint != session_state.current_stint:
            session_state.current_stint = data.stint
            session_state.stint_deltas.clear()
            session_state.stint_rolling_deltas.clear()
            session_state.stint_slopes.clear()

        # 2. Asegurar sesión activa en SQLite (si cambió pista o auto, abrir nueva sesión)
        if (
            session_state.db_session_id is None
            or (
                session_state.track_name is not None
                and data.track_name != "Unknown"
                and session_state.track_name != data.track_name
            )
            or (
                session_state.car_name is not None
                and data.car_name != "Unknown"
                and session_state.car_name != data.car_name
            )
        ):
            session_state.db_session_id = telemetry_db.create_session(
                sim=data.sim,
                track_name=data.track_name,
                car_name=data.car_name,
                compound=data.compound,
                track_temp=data.track_temp,
            )
            session_state.track_name = data.track_name
            session_state.car_name = data.car_name

        # 3. Resolver combustible en kg/litros y corregir tiempo de vuelta
        race_progress = min(1.0, max(0.0, data.lap_number / data.total_laps))
        fuel_kg, fuel_liters, fuel_burned_kg = _resolve_fuel_state(data, race_progress)
        fuel_corrected_time = data.lap_time_seconds + (fuel_burned_kg * 0.033)

        # Calcular consumo real en litros de esta vuelta si no vino explícito
        fuel_used_l = data.fuel_used_liters
        if fuel_used_l is None and fuel_liters is not None and session_state.last_fuel_liters is not None:
            diff_l = round(session_state.last_fuel_liters - fuel_liters, 3)
            if diff_l > 0:
                fuel_used_l = diff_l
        if fuel_liters is not None:
            session_state.last_fuel_liters = fuel_liters

        is_clean_lap = (
            data.is_valid
            and not data.is_in_lap
            and not data.is_out_lap
            and not data.is_fcy_sc
        )

        # Registrar muestra de combustible para media móvil limpia
        session_state.fuel_lap_records.append(
            {
                "fuel_used_l": fuel_used_l,
                "lap_time_s": data.lap_time_seconds,
                "is_valid": data.is_valid,
                "is_in_lap": data.is_in_lap,
                "is_out_lap": data.is_out_lap,
                "is_fcy_sc": data.is_fcy_sc,
            }
        )
        fuel_consumption = calculate_clean_fuel_consumption(session_state.fuel_lap_records)

        # 4. Actualizar ritmo base del piloto (Percentil 10 solo con vueltas limpias y > vuelta 1)
        if data.lap_number > 1 and is_clean_lap:
            session_state.raw_lap_times.append(data.lap_time_seconds)
            session_state.corrected_lap_times.append(fuel_corrected_time)

        if session_state.corrected_lap_times:
            base_pace = float(np.percentile(session_state.corrected_lap_times, 10))
        else:
            base_pace = fuel_corrected_time

        # 5. Calcular Delta actual, Rolling3LapDelta, pendiente y aceleración del stint
        current_delta = fuel_corrected_time - base_pace
        if is_clean_lap:
            session_state.stint_deltas.append(current_delta)

        if session_state.stint_deltas:
            rolling_3lap_delta = float(np.mean(session_state.stint_deltas))
        else:
            rolling_3lap_delta = current_delta

        if is_clean_lap or not session_state.stint_rolling_deltas:
            session_state.stint_rolling_deltas.append(rolling_3lap_delta)

        if len(session_state.stint_rolling_deltas) >= 3:
            stint_slope = float(
                session_state.stint_rolling_deltas[-1] - session_state.stint_rolling_deltas[-3]
            )
        else:
            stint_slope = 0.0

        session_state.stint_slopes.append(stint_slope)
        if len(session_state.stint_slopes) >= 2:
            stint_acceleration = float(session_state.stint_slopes[-1] - session_state.stint_slopes[-2])
        else:
            stint_acceleration = 0.0

        # 6. Persistir vuelta en SQLite y calcular deltas por sector
        lap_id = telemetry_db.record_lap(
            session_id=session_state.db_session_id,
            lap_number=data.lap_number,
            lap_time_s=data.lap_time_seconds,
            s1_s=data.s1_seconds,
            s2_s=data.s2_seconds,
            s3_s=data.s3_seconds,
            fuel_used_l=fuel_used_l,
            tyre_wear_avg=data.tyre_wear_avg,
            fl_wear_pct=data.fl_wear_pct,
            fr_wear_pct=data.fr_wear_pct,
            rl_wear_pct=data.rl_wear_pct,
            rr_wear_pct=data.rr_wear_pct,
            fl_temp_c=data.fl_temp_c,
            fr_temp_c=data.fr_temp_c,
            rl_temp_c=data.rl_temp_c,
            rr_temp_c=data.rr_temp_c,
            coasting_pct=data.coasting_pct,
            full_throttle_pct=data.full_throttle_pct,
            max_brake_temp_c=data.max_brake_temp_c,
            track_wetness=data.track_wetness,
            rain_intensity=data.rain_intensity,
            is_valid=data.is_valid,
            is_in_lap=data.is_in_lap,
            is_out_lap=data.is_out_lap,
            is_fcy_sc=data.is_fcy_sc,
        )

        if data.minisectors:
            telemetry_db.record_minisectors(
                session_id=session_state.db_session_id,
                lap_number=data.lap_number,
                records=data.minisectors,
            )

        sector_deltas = telemetry_db.compute_sector_deltas(
            track_name=data.track_name,
            car_name=data.car_name,
            s1_s=data.s1_seconds,
            s2_s=data.s2_seconds,
            s3_s=data.s3_seconds,
            lap_time_s=data.lap_time_seconds,
        )

        # 7. Consultar al motor XGBoost + Estrategia (0/1/2 paradas, cliff, undercut)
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
            pit_loss_seconds=data.pit_loss_seconds,
            fuel_remaining_kg=fuel_kg,
            stint_acceleration=stint_acceleration,
            tyre_wear_pct=data.tyre_wear_avg,
            wear_laps_remaining=data.wear_laps_remaining,
            gap_ahead=data.gap_ahead,
            gap_behind=data.gap_behind,
        )

        trimmed_pace = calculate_trimmed_lap_average(session_state.raw_lap_times, trim_n=data.trim_n)

        return {
            "session_id": session_state.db_session_id,
            "lap_id": lap_id,
            "base_pace_seconds": round(base_pace, 3),
            "trimmed_avg_lap_time": trimmed_pace["average_lap_time"],
            "trimmed_pace_info": trimmed_pace,
            "current_delta": round(current_delta, 3),
            "fuel_consumption": fuel_consumption,
            "sector_deltas": sector_deltas,
            "strategy": decision_report,
        }
