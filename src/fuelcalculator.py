"""Cálculo de ritmo limpio, consumo de combustible por vuelta y estrategia de tanque."""

from __future__ import annotations

import math
from statistics import median
from typing import Any


# Densidad estándar de combustible de competición (~0.75 kg/L)
FUEL_DENSITY_KG_PER_LITER = 0.75


def liters_to_kg(liters: float) -> float:
    return round(max(0.0, float(liters)) * FUEL_DENSITY_KG_PER_LITER, 3)


def kg_to_liters(kg: float) -> float:
    return round(max(0.0, float(kg)) / FUEL_DENSITY_KG_PER_LITER, 3)


def calculate_trimmed_lap_average(lap_times: list[float], trim_n: int = 1) -> dict[str, Any]:
    """
    Elimina las N vueltas más rápidas y las N más lentas y devuelve el promedio del resto.
    Si todavía no hay suficientes vueltas (> 2 * trim_n), recorta el máximo simétrico posible
    sin vaciar la lista (o promedia todas si hay <= 2 vueltas).
    """
    valid_laps = sorted(t for t in lap_times if t > 0)
    total = len(valid_laps)
    if total == 0:
        return {
            "average_lap_time": 0.0,
            "total_laps": 0,
            "used_laps": 0,
            "trimmed_each_side": 0,
        }

    requested_trim = max(0, int(trim_n))
    if total > 2 * requested_trim:
        effective_trim = requested_trim
    elif total >= 3:
        effective_trim = (total - 1) // 2
    else:
        effective_trim = 0

    trimmed_laps = (
        valid_laps[effective_trim : total - effective_trim]
        if effective_trim > 0
        else valid_laps
    )
    avg_time = sum(trimmed_laps) / len(trimmed_laps)

    return {
        "average_lap_time": round(avg_time, 3),
        "total_laps": total,
        "used_laps": len(trimmed_laps),
        "trimmed_each_side": effective_trim,
    }


def calculate_clean_fuel_consumption(
    lap_records: list[dict[str, Any]],
    window: int = 5,
    max_pace_ratio: float = 1.07,
    min_fuel_l: float = 0.2,
    max_fuel_l: float = 15.0,
) -> dict[str, Any]:
    """
    Calcula el consumo por vuelta usando una media móvil de las últimas `window` vueltas limpias.
    Descarta:
      - Vueltas inválidas (`is_valid == False`)
      - In-laps, Out-laps y vueltas bajo FCY / Safety Car
      - Consumos fuera de rango físico (`[min_fuel_l, max_fuel_l]`)
      - Vueltas lentas por tráfico o bandera amarilla (> `max_pace_ratio` de la mediana limpia)
    """
    candidates: list[dict[str, Any]] = []
    discarded = 0

    for rec in lap_records:
        fuel = rec.get("fuel_used_l")
        if (
            fuel is None
            or not rec.get("is_valid", True)
            or rec.get("is_in_lap", False)
            or rec.get("is_out_lap", False)
            or rec.get("is_fcy_sc", False)
            or not (min_fuel_l <= float(fuel) <= max_fuel_l)
        ):
            discarded += 1
            continue
        candidates.append(rec)

    if not candidates:
        return {
            "fuel_per_lap_liters": None,
            "max_clean_fuel_per_lap": None,
            "clean_laps_used": 0,
            "total_clean_laps": 0,
            "discarded_laps": discarded,
            "window_size": window,
        }

    # Filtrar vueltas anormalmente lentas si hay tiempos de vuelta disponibles
    timed = [float(r["lap_time_s"]) for r in candidates if r.get("lap_time_s") and float(r["lap_time_s"]) > 0]
    pace_limit = median(timed) * max_pace_ratio if len(timed) >= 3 else None

    clean_fuels: list[float] = []
    for rec in candidates:
        lt = rec.get("lap_time_s")
        if pace_limit is not None and lt is not None and float(lt) > pace_limit:
            discarded += 1
            continue
        clean_fuels.append(float(rec["fuel_used_l"]))

    if not clean_fuels:
        return {
            "fuel_per_lap_liters": None,
            "max_clean_fuel_per_lap": None,
            "clean_laps_used": 0,
            "total_clean_laps": 0,
            "discarded_laps": discarded,
            "window_size": window,
        }

    effective_window = max(1, int(window))
    recent = clean_fuels[-effective_window:]
    rolling_avg = sum(recent) / len(recent)

    return {
        "fuel_per_lap_liters": round(rolling_avg, 3),
        "max_clean_fuel_per_lap": round(max(recent), 3),
        "clean_laps_used": len(recent),
        "total_clean_laps": len(clean_fuels),
        "discarded_laps": discarded,
        "window_size": effective_window,
    }


def calculate_fuel_strategy(
    avg_lap_time_sec: float,
    fuel_per_lap_liters: float,
    race_minutes: int = 45,
    qualy_push_laps: int = 3,
    tank_capacity_liters: float = 100.0,
    *,
    total_laps: int | None = None,
    formation_lap: bool = True,
    safety_margin_laps: float = 1.0,
    leader_pace_factor: float = 1.0,
    fuel_save_pct: float = 0.06,
    lift_and_coast_time_loss_s: float = 0.35,
    pit_loss_seconds: float = 25.0,
) -> dict[str, Any]:
    """Calcula combustible necesario para Qualy y Carrera (Push vs Ahorro) con margen configurable."""
    if avg_lap_time_sec <= 0 or fuel_per_lap_liters <= 0 or tank_capacity_liters <= 0:
        return {"error": "Datos insuficientes o inválidos de vuelta, consumo o tanque."}

    # 1. Cálculo para Clasificación (Out-lap + vueltas rápidas + In-lap + margen 1.5L)
    total_qualy_laps = max(1, int(qualy_push_laps)) + 2
    qualy_fuel = round((total_qualy_laps * fuel_per_lap_liters) + 1.5, 1)

    # 2. Cálculo para Carrera (por vueltas explícitas o por tiempo ajustado al ritmo del líder)
    if total_laps is not None and total_laps > 0:
        estimated_laps = int(total_laps)
    else:
        effective_lap_time = avg_lap_time_sec * max(0.85, min(1.05, float(leader_pace_factor)))
        total_race_seconds = max(1, int(race_minutes)) * 60
        estimated_laps = math.ceil(total_race_seconds / effective_lap_time)

    extra_laps = (1.0 if formation_lap else 0.0) + max(0.0, float(safety_margin_laps))
    safe_race_laps = round(estimated_laps + extra_laps, 2)

    race_fuel_push = round(safe_race_laps * fuel_per_lap_liters, 1)
    # Escenario Lift & Coast (ahorro configurable, por defecto 6%)
    save_factor = max(0.75, min(0.99, 1.0 - float(fuel_save_pct)))
    fuel_per_lap_save = fuel_per_lap_liters * save_factor
    race_fuel_save = round(safe_race_laps * fuel_per_lap_save, 1)

    # 3. Paradas en boxes necesarias según capacidad real del tanque
    stops_push = max(0, math.ceil(race_fuel_push / tank_capacity_liters) - 1)
    stops_save = max(0, math.ceil(race_fuel_save / tank_capacity_liters) - 1)
    can_save_a_stop = stops_save < stops_push

    # 4. Evaluar si el ahorro de parada realmente compensa el tiempo perdido por Lift & Coast
    if can_save_a_stop:
        stops_saved = stops_push - stops_save
        net_time_gain = round(
            (stops_saved * pit_loss_seconds) - (estimated_laps * lift_and_coast_time_loss_s),
            2,
        )
    else:
        net_time_gain = round(-(estimated_laps * lift_and_coast_time_loss_s), 2)

    return {
        "estimated_race_laps": estimated_laps,
        "safe_laps_with_margin": int(math.ceil(safe_race_laps)),
        "qualy_fuel_liters": qualy_fuel,
        "qualy_laps_included": total_qualy_laps,
        "race_fuel_push_liters": race_fuel_push,
        "pit_stops_push": stops_push,
        "race_fuel_save_liters": race_fuel_save,
        "pit_stops_save": stops_save,
        "can_save_a_stop": can_save_a_stop,
        "tank_capacity_liters": round(float(tank_capacity_liters), 1),
        "net_time_gain_saving_stop_s": net_time_gain,
        "recommend_fuel_save": can_save_a_stop and net_time_gain > 0.0,
    }


def calculate_recommended_fuel_load(
    *,
    fuel_remaining_liters: float,
    fuel_per_lap_liters: float | None,
    tank_capacity_liters: float = 100.0,
    avg_lap_time_sec: float | None = None,
    session_time_remaining_s: float | None = None,
    session_laps_remaining: int | None = None,
    session_type: str = "RACE",
    qualy_laps: float = 2.5,
    practice_stint_laps: int = 10,
    default_stint_laps: int = 15,
    safety_margin_laps: float = 1.0,
) -> dict[str, Any]:
    """
    Calcula métricas en vivo de combustible para overlay y radio diferenciadas por sesión:
      - QUALY: `avg_fuel_per_lap * 2.5` (out-lap + vuelta lanzada + 0.5 margen) -> `Qualy (2.5v): XX.X L`
      - PRACTICE: consumo real + dos referencias rápidas: `Qualy (2.5v)` y `Stint 10v`
        (o duración restante de sesión si viene en rF2Scoring)
      - RACE: combustible para terminar la carrera/stint con +1.0 vuelta de margen (`Fuel to finish`)
    """
    tank_cap = max(1.0, float(tank_capacity_liters))
    current_fuel = max(0.0, float(fuel_remaining_liters))
    margin = max(0.0, float(safety_margin_laps))
    norm_session = (session_type or "RACE").strip().upper()
    if norm_session not in ("QUALY", "PRACTICE", "RACE", "WARMUP"):
        norm_session = "RACE"

    if fuel_per_lap_liters is None or float(fuel_per_lap_liters) <= 0.0:
        return {
            "session_type": norm_session,
            "fuel_per_lap_liters": None,
            "laps_remaining_in_tank": None,
            "target_laps": None,
            "target_laps_with_margin": None,
            "recommended_total_fuel_liters": None,
            "fuel_to_add_liters": None,
            "uncapped_fuel_needed_liters": None,
            "qualy_fuel_liters": None,
            "stint_ref_laps": None,
            "stint_ref_fuel_liters": None,
            "target_source": "insufficient_data",
            "safety_margin_laps": margin,
            "overlay_label": "Cargar: midiendo vueltas limpias...",
        }

    fpl = float(fuel_per_lap_liters)
    laps_in_tank = round(current_fuel / fpl, 1)
    q_laps = max(1.0, float(qualy_laps))
    qualy_fuel = round(min(tank_cap, q_laps * fpl), 1)

    has_session_laps = session_laps_remaining is not None and 0 < int(session_laps_remaining) < 5000
    has_session_time = (
        session_time_remaining_s is not None
        and float(session_time_remaining_s) > 0.0
        and avg_lap_time_sec is not None
        and float(avg_lap_time_sec) > 10.0
    )

    if norm_session == "QUALY":
        target_laps_with_margin = round(q_laps, 1)
        uncapped_needed = round(q_laps * fpl, 1)
        recommended_total = qualy_fuel
        fuel_to_add = round(max(0.0, recommended_total - current_fuel), 1)
        overlay_label = f"Qualy ({q_laps:.1f}v): {recommended_total:.1f} L"
        return {
            "session_type": norm_session,
            "fuel_per_lap_liters": round(fpl, 2),
            "laps_remaining_in_tank": laps_in_tank,
            "target_laps": 2,
            "target_laps_with_margin": target_laps_with_margin,
            "recommended_total_fuel_liters": recommended_total,
            "fuel_to_add_liters": fuel_to_add,
            "uncapped_fuel_needed_liters": uncapped_needed,
            "qualy_fuel_liters": qualy_fuel,
            "stint_ref_laps": None,
            "stint_ref_fuel_liters": None,
            "target_source": "qualy",
            "safety_margin_laps": round(max(0.0, q_laps - 2.0), 1),
            "overlay_label": overlay_label,
        }

    if norm_session in ("PRACTICE", "WARMUP"):
        if has_session_laps:
            stint_laps = int(session_laps_remaining)  # type: ignore[arg-type]
            stint_laps_with_margin = round(stint_laps + margin, 1)
            uncapped_needed = round(stint_laps_with_margin * fpl, 1)
            stint_fuel = round(min(tank_cap, uncapped_needed), 1)
            stint_label = f"Sesión ({stint_laps}+1v): {stint_fuel:.1f} L"
            target_source = "session_laps"
        elif has_session_time:
            stint_laps = max(1, math.ceil(float(session_time_remaining_s) / float(avg_lap_time_sec)))  # type: ignore[arg-type]
            stint_laps_with_margin = round(stint_laps + margin, 1)
            uncapped_needed = round(stint_laps_with_margin * fpl, 1)
            stint_fuel = round(min(tank_cap, uncapped_needed), 1)
            stint_label = f"Sesión ({stint_laps}+1v): {stint_fuel:.1f} L"
            target_source = "session_time"
        else:
            stint_laps = max(1, int(practice_stint_laps))
            stint_laps_with_margin = float(stint_laps)
            uncapped_needed = round(stint_laps * fpl, 1)
            stint_fuel = round(min(tank_cap, uncapped_needed), 1)
            stint_label = f"Stint {stint_laps}v: {stint_fuel:.1f} L"
            target_source = "practice_stint"

        fuel_to_add = round(max(0.0, stint_fuel - current_fuel), 1)
        overlay_label = f"Qualy ({q_laps:.1f}v): {qualy_fuel:.1f} L · {stint_label}"
        return {
            "session_type": norm_session,
            "fuel_per_lap_liters": round(fpl, 2),
            "laps_remaining_in_tank": laps_in_tank,
            "target_laps": stint_laps,
            "target_laps_with_margin": stint_laps_with_margin,
            "recommended_total_fuel_liters": stint_fuel,
            "fuel_to_add_liters": fuel_to_add,
            "uncapped_fuel_needed_liters": uncapped_needed,
            "qualy_fuel_liters": qualy_fuel,
            "stint_ref_laps": stint_laps,
            "stint_ref_fuel_liters": stint_fuel,
            "target_source": target_source,
            "safety_margin_laps": margin,
            "overlay_label": overlay_label,
        }

    # RACE: combustible para terminar la carrera/stint con +1.0 vuelta de margen
    if has_session_laps:
        target_laps = int(session_laps_remaining)  # type: ignore[arg-type]
        target_source = "session_laps"
    elif has_session_time:
        target_laps = max(1, math.ceil(float(session_time_remaining_s) / float(avg_lap_time_sec)))  # type: ignore[arg-type]
        target_source = "session_time"
    else:
        target_laps = max(1, int(default_stint_laps))
        target_source = "standard_stint"

    target_laps_with_margin = round(target_laps + margin, 1)
    uncapped_needed = round(target_laps_with_margin * fpl, 1)
    recommended_total = round(min(tank_cap, uncapped_needed), 1)
    fuel_to_add = round(max(0.0, recommended_total - current_fuel), 1)
    if fuel_to_add > 0.0:
        overlay_label = f"Fuel to finish: {recommended_total:.1f} L (+{fuel_to_add:.1f}L)"
    else:
        overlay_label = f"Fuel to finish: {recommended_total:.1f} L (OK)"

    return {
        "session_type": norm_session,
        "fuel_per_lap_liters": round(fpl, 2),
        "laps_remaining_in_tank": laps_in_tank,
        "target_laps": target_laps,
        "target_laps_with_margin": target_laps_with_margin,
        "recommended_total_fuel_liters": recommended_total,
        "fuel_to_add_liters": fuel_to_add,
        "uncapped_fuel_needed_liters": uncapped_needed,
        "qualy_fuel_liters": qualy_fuel,
        "stint_ref_laps": target_laps,
        "stint_ref_fuel_liters": recommended_total,
        "target_source": target_source,
        "safety_margin_laps": margin,
        "overlay_label": overlay_label,
    }
