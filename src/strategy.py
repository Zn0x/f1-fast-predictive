"""Motor de predicción de degradación (XGBoost) y estrategia de paradas (0/1/2 stops, cliff, undercut)."""

from __future__ import annotations

import json
import os
from typing import Any
import pandas as pd
import xgboost as xgb


# Columnas v3 (sin copias monótonas redundantes ni leakage) y fallback v2
FEATURES_V3 = [
    "CompoundHardness",
    "TyreLife",
    "Stint",
    "RaceProgress",
    "TrackTemp",
    "TempDelta",
    "ThermalStress",
    "Rolling3LapDelta",
    "StintDeltaSlope",
    "StintDeltaAccel",
]

FEATURES_V2 = [
    "CompoundHardness",
    "TyreLife",
    "TyreLifeSquared",
    "FutureTyreLife",
    "FutureTyreLifeSquared",
    "Stint",
    "FuelRemainingKg",
    "RaceProgress",
    "TrackTemp",
    "AirTemp",
    "ThermalStress",
    "Rolling3LapDelta",
    "StintDeltaSlope",
]

FEATURES = FEATURES_V3

COMPOUND_MAP = {"SOFT": 1, "MEDIUM": 2, "HARD": 3}

# Tasa base de degradación por vuelta (s/vuelta) y umbral de cliff aproximado (vueltas) por compuesto
COMPOUND_BASE_DEG = {
    "SOFT": 0.095,
    "MEDIUM": 0.055,
    "HARD": 0.032,
}
COMPOUND_CLIFF_LAP = {
    "SOFT": 16,
    "MEDIUM": 26,
    "HARD": 38,
}


def normalize_dry_compound(compound: str) -> tuple[str, int, bool]:
    """Normaliza el compuesto a SOFT/MEDIUM/HARD con fallback seguro sin lanzar KeyError."""
    raw = (compound or "").strip().upper()
    if raw in COMPOUND_MAP:
        return raw, COMPOUND_MAP[raw], False
    if any(k in raw for k in ("WET", "INTER", "RAIN", "LLUVIA")):
        return "MEDIUM", 2, True
    if "SOFT" in raw or "BLAND" in raw:
        return "SOFT", 1, False
    if "MED" in raw:
        return "MEDIUM", 2, False
    if "HARD" in raw or "DUR" in raw:
        return "HARD", 3, False
    # UNKNOWN u otro compuesto -> fallback a MEDIUM para inferencia del modelo seco
    return "MEDIUM", 2, True


def load_trained_model(model_path: str | None = None) -> xgb.XGBRegressor:
    """
    Carga el modelo XGBoost entrenado desde disco.
    Por defecto lee models/model_metadata.json (priorizando v3 incremental, con fallback a v2).
    """
    meta_path = os.path.join("models", "model_metadata.json")
    feature_names = FEATURES_V2
    target_mode = "absolute"
    resolved_path = model_path

    if resolved_path is None:
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            candidate = os.path.join("models", meta.get("model_file", "xgb_tyre_degradation_v3.json"))
            if os.path.exists(candidate):
                resolved_path = candidate
                feature_names = list(meta.get("features", FEATURES_V3))
                target_mode = str(meta.get("target_mode", "absolute"))
        if resolved_path is None:
            v3_default = os.path.join("models", "xgb_tyre_degradation_v3.json")
            if os.path.exists(v3_default):
                resolved_path = v3_default
                feature_names = FEATURES_V3
                target_mode = "incremental"
            else:
                resolved_path = os.path.join("models", "xgb_tyre_degradation_v2.json")
                feature_names = FEATURES_V2
                target_mode = "absolute"
    elif "v3" in os.path.basename(resolved_path):
        feature_names = FEATURES_V3
        target_mode = "incremental"

    model = xgb.XGBRegressor()
    model.load_model(resolved_path)
    setattr(model, "_feature_names", feature_names)
    setattr(model, "_target_mode", target_mode)
    return model


def predict_future_delta(model: xgb.XGBRegressor, telemetry_state: dict[str, Any]) -> float:
    """
    Recibe el estado actual del auto en pista y predice cuántos segundos
    por vuelta va a perder respecto al ritmo base dentro de 3 vueltas.
    Si el modelo es v3 (incremental), suma el incremento predicho al Rolling3LapDelta actual.
    """
    feature_names = getattr(model, "_feature_names", FEATURES_V2)
    target_mode = getattr(model, "_target_mode", "absolute")
    input_df = pd.DataFrame([telemetry_state])[feature_names]
    raw_pred = float(model.predict(input_df)[0])
    if target_mode == "incremental":
        return float(telemetry_state["Rolling3LapDelta"]) + raw_pred
    return raw_pred


def project_stint_time_loss(
    laps_to_run: int,
    *,
    start_tyre_life: int,
    start_delta: float,
    deg_rate_per_lap: float,
    cliff_lap: int,
) -> float:
    """
    Proyecta el tiempo acumulado perdido por degradación durante `laps_to_run` vueltas,
    incorporando penalización no lineal cuando el neumático supera su `cliff_lap`.
    """
    if laps_to_run <= 0:
        return 0.0

    total_loss = 0.0
    current_delta = max(0.0, float(start_delta))
    base_rate = max(0.015, float(deg_rate_per_lap))

    for step in range(1, laps_to_run + 1):
        age = start_tyre_life + step
        if age > cliff_lap:
            # Aceleración progresiva al entrar en el cliff
            laps_past_cliff = age - cliff_lap
            step_deg = base_rate * (1.0 + 0.28 * laps_past_cliff)
        else:
            step_deg = base_rate
        current_delta += step_deg
        total_loss += current_delta

    return round(total_loss, 3)


def compare_stop_strategies(
    *,
    current_lap: int,
    total_laps: int,
    compound: str,
    tyre_life: int,
    rolling_3lap_delta: float,
    predicted_delta_plus3: float,
    track_temp: float,
    pit_loss_seconds: float = 21.5,
) -> dict[str, Any]:
    """
    Compara el tiempo total acumulado restante bajo 0, 1 y 2 paradas adicionales,
    y determina la vuelta óptima de parada y la ventana de pit.
    """
    laps_remaining = max(0, total_laps - current_lap)
    if laps_remaining == 0:
        return {
            "laps_remaining": 0,
            "zero_stop_loss_s": 0.0,
            "one_stop_box_now_loss_s": pit_loss_seconds,
            "one_stop_best_loss_s": pit_loss_seconds,
            "two_stop_best_loss_s": None,
            "recommended_stops": 0,
            "optimal_pit_lap": None,
            "pit_window": None,
        }

    norm_comp, _, _ = normalize_dry_compound(compound)
    temp_factor = 1.0 + max(-0.15, min(0.35, (track_temp - 30.0) * 0.012))

    # Tasa de degradación efectiva combinando física del compuesto y señal del modelo XGBoost
    model_implied_rate = max(0.0, (predicted_delta_plus3 - rolling_3lap_delta) / 3.0)
    base_rate = COMPOUND_BASE_DEG[norm_comp] * temp_factor
    current_deg_rate = max(base_rate * 0.8, 0.55 * base_rate + 0.45 * model_implied_rate)
    current_cliff = max(8, int(round(COMPOUND_CLIFF_LAP[norm_comp] / temp_factor)))

    # Compuesto fresco de reemplazo (si viene en SOFT/MEDIUM, asumimos stint nuevo equivalente a MEDIUM/HARD)
    next_comp = "HARD" if norm_comp in ("SOFT", "MEDIUM") else "MEDIUM"
    next_deg_rate = COMPOUND_BASE_DEG[next_comp] * temp_factor
    next_cliff = max(10, int(round(COMPOUND_CLIFF_LAP[next_comp] / temp_factor)))

    # Escenario 0 paradas adicionales: llegar al final con las gomas actuales
    zero_stop_loss = project_stint_time_loss(
        laps_remaining,
        start_tyre_life=tyre_life,
        start_delta=max(0.0, rolling_3lap_delta),
        deg_rate_per_lap=current_deg_rate,
        cliff_lap=current_cliff,
    )

    # Escenario 1 parada adicional: evaluar cada vuelta de parada p in [0, laps_remaining - 1]
    one_stop_costs: list[tuple[int, float]] = []
    for wait_laps in range(0, laps_remaining):
        before_pit = project_stint_time_loss(
            wait_laps,
            start_tyre_life=tyre_life,
            start_delta=max(0.0, rolling_3lap_delta),
            deg_rate_per_lap=current_deg_rate,
            cliff_lap=current_cliff,
        )
        after_pit = project_stint_time_loss(
            laps_remaining - wait_laps,
            start_tyre_life=0,
            start_delta=0.05,
            deg_rate_per_lap=next_deg_rate,
            cliff_lap=next_cliff,
        )
        total_1stop = round(before_pit + pit_loss_seconds + after_pit, 3)
        one_stop_costs.append((current_lap + wait_laps, total_1stop))

    one_stop_box_now_loss = one_stop_costs[0][1]
    best_1stop_lap, best_1stop_loss = min(one_stop_costs, key=lambda x: x[1])

    # Ventana de pit: vueltas dentro de +1.5s de la vuelta óptima de 1 parada
    window_laps = [lap for lap, cost in one_stop_costs if cost <= best_1stop_loss + 1.5]
    pit_window = [min(window_laps), max(window_laps)] if window_laps else [best_1stop_lap, best_1stop_lap]

    # Escenario 2 paradas adicionales (solo tiene sentido si quedan >= 14 vueltas)
    two_stop_best_loss: float | None = None
    if laps_remaining >= 14:
        # Evaluar dividir el resto de la carrera en 3 stints (2 paradas)
        best_2stop = float("inf")
        step_candidates = range(0, max(1, laps_remaining - 8), 2)
        for wait1 in step_candidates:
            rem_after_1 = laps_remaining - wait1
            stint2 = rem_after_1 // 2
            stint3 = rem_after_1 - stint2
            loss1 = project_stint_time_loss(
                wait1,
                start_tyre_life=tyre_life,
                start_delta=max(0.0, rolling_3lap_delta),
                deg_rate_per_lap=current_deg_rate,
                cliff_lap=current_cliff,
            )
            loss2 = project_stint_time_loss(
                stint2,
                start_tyre_life=0,
                start_delta=0.05,
                deg_rate_per_lap=COMPOUND_BASE_DEG["MEDIUM"] * temp_factor,
                cliff_lap=max(10, int(round(COMPOUND_CLIFF_LAP["MEDIUM"] / temp_factor))),
            )
            loss3 = project_stint_time_loss(
                stint3,
                start_tyre_life=0,
                start_delta=0.05,
                deg_rate_per_lap=COMPOUND_BASE_DEG["SOFT"] * temp_factor,
                cliff_lap=max(8, int(round(COMPOUND_CLIFF_LAP["SOFT"] / temp_factor))),
            )
            total_2stop = round(loss1 + loss2 + loss3 + (2.0 * pit_loss_seconds), 3)
            if total_2stop < best_2stop:
                best_2stop = total_2stop
        two_stop_best_loss = round(best_2stop, 3)

    candidates = [(0, zero_stop_loss), (1, best_1stop_loss)]
    if two_stop_best_loss is not None:
        candidates.append((2, two_stop_best_loss))
    recommended_stops = min(candidates, key=lambda x: x[1])[0]

    return {
        "laps_remaining": laps_remaining,
        "zero_stop_loss_s": zero_stop_loss,
        "one_stop_box_now_loss_s": one_stop_box_now_loss,
        "one_stop_best_loss_s": best_1stop_loss,
        "two_stop_best_loss_s": two_stop_best_loss,
        "recommended_stops": recommended_stops,
        "optimal_pit_lap": best_1stop_lap if recommended_stops >= 1 else None,
        "pit_window": pit_window if recommended_stops >= 1 else None,
        "next_compound_suggestion": next_comp if recommended_stops >= 1 else None,
    }


def detect_tire_cliff(
    *,
    rolling_3lap_delta: float,
    predicted_delta_plus3: float,
    stint_slope: float,
    stint_acceleration: float = 0.0,
    tyre_wear_pct: float | None = None,
    wear_laps_remaining: float | None = None,
) -> dict[str, Any]:
    """Detecta aproximación o entrada en el tire cliff combinando ritmo, pendiente y desgaste físico."""
    reasons: list[str] = []
    score = 0

    delta_jump = predicted_delta_plus3 - rolling_3lap_delta

    if predicted_delta_plus3 >= 1.35:
        score += 2
        reasons.append(f"Delta proyectado +3v crítico ({predicted_delta_plus3:+.2f}s)")
    elif predicted_delta_plus3 >= 0.95:
        score += 1
        reasons.append(f"Delta proyectado +3v elevado ({predicted_delta_plus3:+.2f}s)")

    if stint_slope >= 0.25 or delta_jump >= 0.35:
        score += 2
        reasons.append(f"Caída acelerada de ritmo (pendiente {stint_slope:+.2f}s, salto {delta_jump:+.2f}s)")
    elif stint_slope >= 0.14 or stint_acceleration >= 0.10:
        score += 1
        reasons.append(f"Tendencia creciente de degradación (pendiente {stint_slope:+.2f}s)")

    if tyre_wear_pct is not None:
        if tyre_wear_pct < 30.0:
            score += 3
            reasons.append(f"Desgaste físico crítico ({tyre_wear_pct:.0f}% vida)")
        elif tyre_wear_pct < 42.0:
            score += 1
            reasons.append(f"Desgaste físico alto ({tyre_wear_pct:.0f}% vida)")

    if wear_laps_remaining is not None and wear_laps_remaining <= 3.0:
        score += 2
        reasons.append(f"Autonomía estimada de goma baja (~{wear_laps_remaining:.1f}v)")

    if score >= 4:
        risk = "CRITICAL"
    elif score >= 3:
        risk = "HIGH"
    elif score >= 1:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "cliff_detected": risk in ("HIGH", "CRITICAL"),
        "cliff_risk": risk,
        "reasons": reasons,
    }


def evaluate_undercut(
    *,
    gap_ahead: float | None,
    gap_behind: float | None,
    tyre_life: int,
    rolling_3lap_delta: float,
    predicted_delta_plus3: float,
    pit_loss_seconds: float,
    in_pit_window: bool,
) -> dict[str, Any]:
    """Evalúa si existe una ventana real de undercut considerando ritmo nuevo y tráfico al salir."""
    if gap_ahead is None:
        return {"viable": False, "estimated_gain_s": 0.0, "reason": "Sin dato de gap adelante"}
    if not (0.15 <= gap_ahead <= 2.2):
        return {"viable": False, "estimated_gain_s": 0.0, "reason": "Gap fuera de rango de undercut (0.15-2.2s)"}
    if tyre_life < 5:
        return {"viable": False, "estimated_gain_s": 0.0, "reason": "Goma demasiado joven para undercut"}

    # Ganancia estimada en 2 vueltas con goma fresca vs rival en goma usada
    fresh_gain_per_lap = max(0.0, (rolling_3lap_delta + predicted_delta_plus3) / 2.0 - 0.08)
    estimated_gain = round(fresh_gain_per_lap * 1.8, 2)

    # Chequeo simple de tráfico detrás si tenemos el dato
    traffic_risk = gap_behind is not None and gap_behind < (pit_loss_seconds * 0.25)

    if not in_pit_window and predicted_delta_plus3 < 0.75:
        return {
            "viable": False,
            "estimated_gain_s": estimated_gain,
            "reason": "Fuera de ventana de parada óptima",
        }
    if estimated_gain < max(0.6, gap_ahead * 0.65):
        return {
            "viable": False,
            "estimated_gain_s": estimated_gain,
            "reason": f"Ganancia estimada insuficiente ({estimated_gain:.2f}s vs gap {gap_ahead:.2f}s)",
        }
    if traffic_risk:
        return {
            "viable": False,
            "estimated_gain_s": estimated_gain,
            "reason": "Riesgo de salir en tráfico detrás",
        }

    return {
        "viable": True,
        "estimated_gain_s": estimated_gain,
        "reason": f"Undercut viable: rival a {gap_ahead:.2f}s, ganancia est. {estimated_gain:.2f}s en 2 vueltas",
    }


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
    *,
    stint_acceleration: float = 0.0,
    tyre_wear_pct: float | None = None,
    wear_laps_remaining: float | None = None,
    gap_ahead: float | None = None,
    gap_behind: float | None = None,
) -> dict[str, Any]:
    """
    Evalúa la estrategia completa para el resto de la carrera:
      - Predicción XGBoost de degradación a +3 vueltas.
      - Comparación 0 vs 1 vs 2 paradas sobre todas las vueltas restantes.
      - Detección de tire cliff y evaluación de undercut.
    """
    norm_compound, hardness, is_fallback_compound = normalize_dry_compound(compound)

    safe_total_laps = max(1, int(total_laps))
    race_progress = min(1.0, max(0.0, current_lap / safe_total_laps))
    fuel_remaining = (
        float(fuel_remaining_kg)
        if fuel_remaining_kg is not None
        else 110.0 * max(0.0, 1.0 - race_progress)
    )

    state = {
        "CompoundHardness": hardness,
        "TyreLife": tyre_life,
        "TyreLifeSquared": tyre_life ** 2,
        "FutureTyreLife": tyre_life + 3,
        "FutureTyreLifeSquared": (tyre_life + 3) ** 2,
        "Stint": stint,
        "FuelRemainingKg": fuel_remaining,
        "RaceProgress": race_progress,
        "TrackTemp": track_temp,
        "AirTemp": air_temp,
        "TempDelta": track_temp - air_temp,
        "ThermalStress": (track_temp * tyre_life) / hardness,
        "Rolling3LapDelta": rolling_3lap_delta,
        "StintDeltaSlope": stint_slope,
        "StintDeltaAccel": stint_acceleration,
    }

    predicted_delta_plus3 = predict_future_delta(model, state)

    comparison = compare_stop_strategies(
        current_lap=current_lap,
        total_laps=safe_total_laps,
        compound=norm_compound,
        tyre_life=tyre_life,
        rolling_3lap_delta=rolling_3lap_delta,
        predicted_delta_plus3=predicted_delta_plus3,
        track_temp=track_temp,
        pit_loss_seconds=pit_loss_seconds,
    )

    cliff = detect_tire_cliff(
        rolling_3lap_delta=rolling_3lap_delta,
        predicted_delta_plus3=predicted_delta_plus3,
        stint_slope=stint_slope,
        stint_acceleration=stint_acceleration,
        tyre_wear_pct=tyre_wear_pct,
        wear_laps_remaining=wear_laps_remaining,
    )

    laps_remaining = comparison["laps_remaining"]
    pit_window = comparison["pit_window"]
    in_pit_window = (
        pit_window is not None and pit_window[0] <= current_lap <= pit_window[1]
    )
    optimal_pit_lap = comparison["optimal_pit_lap"]

    undercut = evaluate_undercut(
        gap_ahead=gap_ahead,
        gap_behind=gap_behind,
        tyre_life=tyre_life,
        rolling_3lap_delta=rolling_3lap_delta,
        predicted_delta_plus3=predicted_delta_plus3,
        pit_loss_seconds=pit_loss_seconds,
        in_pit_window=in_pit_window,
    )

    # Decisión final del ingeniero de pista
    if laps_remaining <= 4 and cliff["cliff_risk"] != "CRITICAL":
        call = "STAY OUT (Quedan muy pocas vueltas para recuperar un pit stop)"
    elif cliff["cliff_detected"] and laps_remaining > 2:
        call = "BOX BOX (Tire cliff detectado: conviene parar ahora)"
    elif comparison["recommended_stops"] >= 1 and (
        optimal_pit_lap == current_lap
        or comparison["one_stop_box_now_loss_s"] < comparison["zero_stop_loss_s"] - 1.0
        and in_pit_window
        and (undercut["viable"] or current_lap >= optimal_pit_lap)
    ):
        if undercut["viable"]:
            call = "BOX BOX (Ventana de undercut abierta: parar ahora)"
        else:
            call = "BOX BOX (Ventana óptima de parada alcanzada)"
    elif (
        comparison["recommended_stops"] >= 1
        and pit_window is not None
        and (in_pit_window or current_lap >= pit_window[0] - 2)
    ) or predicted_delta_plus3 > 0.90:
        call = "PIT WINDOW OPEN (Preparar parada en las próximas 1-2 vueltas)"
    else:
        call = "STAY OUT (Ritmo estable, seguí empujando)"

    result: dict[str, Any] = {
        "Lap": f"{current_lap}/{safe_total_laps}",
        "Tyre": f"{compound} ({tyre_life} vueltas)",
        "CurrentDelta": round(rolling_3lap_delta, 3),
        "PredictedDelta_Plus3": round(predicted_delta_plus3, 3),
        "Decision": call,
        "RecommendedStops": comparison["recommended_stops"],
        "OptimalPitLap": optimal_pit_lap,
        "PitWindow": pit_window,
        "PitLossSeconds": pit_loss_seconds,
        "StrategyComparison": comparison,
        "TireCliff": cliff,
        "Undercut": undercut,
    }
    if is_fallback_compound:
        result["CompoundWarning"] = (
            f"Compuesto '{compound}' no está en el dominio seco F1; inferencia calculada como MEDIUM."
        )
    return result


# --- Prueba de simulación en consola ---
if __name__ == "__main__":
    xgb_model = load_trained_model()

    print("=== SIMULACIÓN 1: Neumático Medio joven en buena temperatura ===")
    res1 = evaluate_pit_strategy(
        model=xgb_model,
        current_lap=10,
        total_laps=53,
        compound="MEDIUM",
        tyre_life=10,
        stint=1,
        track_temp=34.0,
        air_temp=24.0,
        rolling_3lap_delta=0.25,
        stint_slope=0.02,
    )
    for k, v in res1.items():
        print(f"  {k}: {v}")

    print("\n=== SIMULACIÓN 2: Neumático Blando al límite con asfalto caliente ===")
    res2 = evaluate_pit_strategy(
        model=xgb_model,
        current_lap=22,
        total_laps=53,
        compound="SOFT",
        tyre_life=19,
        stint=1,
        track_temp=44.0,
        air_temp=29.0,
        rolling_3lap_delta=1.15,
        stint_slope=0.28,
        gap_ahead=1.1,
    )
    for k, v in res2.items():
        print(f"  {k}: {v}")
