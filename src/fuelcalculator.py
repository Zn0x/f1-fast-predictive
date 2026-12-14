import math


def calculate_trimmed_lap_average(lap_times: list[float], trim_n: int = 1) -> dict:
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


def calculate_fuel_strategy(
    avg_lap_time_sec: float,
    fuel_per_lap_liters: float,
    race_minutes: int = 45,
    qualy_push_laps: int = 3,
    tank_capacity_liters: float = 100.0,
) -> dict:
    """Calcula combustible necesario para Qualy y Carrera (Push vs Ahorro)."""
    if avg_lap_time_sec <= 0 or fuel_per_lap_liters <= 0:
        return {"error": "Datos insuficientes de vuelta o consumo."}

    # 1. Cálculo para Clasificación (Out-lap + vueltas rápidas + In-lap + margen 1.5L)
    total_qualy_laps = qualy_push_laps + 2
    qualy_fuel = round((total_qualy_laps * fuel_per_lap_liters) + 1.5, 1)

    # 2. Cálculo para Carrera por tiempo
    total_race_seconds = race_minutes * 60
    estimated_laps = math.ceil(total_race_seconds / avg_lap_time_sec)
    # +2 vueltas (vuelta de formación + margen de seguridad por si el líder corta justo)
    safe_race_laps = estimated_laps + 2

    race_fuel_push = round(safe_race_laps * fuel_per_lap_liters, 1)
    # Escenario Lift & Coast (~6% de ahorro de combustible)
    fuel_per_lap_save = fuel_per_lap_liters * 0.94
    race_fuel_save = round(safe_race_laps * fuel_per_lap_save, 1)

    # 3. Paradas en boxes necesarias según capacidad del tanque
    stops_push = max(0, math.ceil(race_fuel_push / tank_capacity_liters) - 1)
    stops_save = max(0, math.ceil(race_fuel_save / tank_capacity_liters) - 1)

    return {
        "estimated_race_laps": estimated_laps,
        "safe_laps_with_margin": safe_race_laps,
        "qualy_fuel_liters": qualy_fuel,
        "qualy_laps_included": total_qualy_laps,
        "race_fuel_push_liters": race_fuel_push,
        "pit_stops_push": stops_push,
        "race_fuel_save_liters": race_fuel_save,
        "pit_stops_save": stops_save,
        "can_save_a_stop": stops_save < stops_push,
    }