"""Asesor de setup en tiempo real y post-tanda enfocado en Electrónica y Aerodinámica."""

from __future__ import annotations

from typing import Any


# Diccionario base de perfiles aerodinámicos de circuitos LMU / WEC / F1
TRACK_AERO_PROFILES: dict[str, dict[str, str]] = {
    # Baja carga aerodinámica
    "le mans": {
        "profile": "baja",
        "base_wing": "Ala trasera baja (priorizar velocidad punta en Mulsanne).",
    },
    "sarthe": {
        "profile": "baja",
        "base_wing": "Ala trasera baja (priorizar velocidad punta en Mulsanne).",
    },
    "monza": {
        "profile": "baja",
        "base_wing": "Ala trasera baja (rectas largas, priorizar eficiencia en drag).",
    },
    "baku": {
        "profile": "baja",
        "base_wing": "Ala trasera baja-media para recta principal sin perder tracción en sector 2.",
    },
    # Carga aerodinámica media
    "spa": {
        "profile": "media",
        "base_wing": "Ala trasera media (compromiso entre Kemmel y sector 2 de alta velocidad).",
    },
    "sebring": {
        "profile": "media",
        "base_wing": "Ala trasera media (estabilidad en baches y curva rápida 17).",
    },
    "bahrain": {
        "profile": "media",
        "base_wing": "Ala trasera media (balance entre rectas y tracción en salidas lentas).",
    },
    "portimao": {
        "profile": "media",
        "base_wing": "Ala trasera media (apoyo en cambios de rasante y curva final).",
    },
    "algarve": {
        "profile": "media",
        "base_wing": "Ala trasera media (apoyo en cambios de rasante y curva final).",
    },
    "fuji": {
        "profile": "media",
        "base_wing": "Ala trasera media (recta principal de 1.5 km vs sector 3 técnico).",
    },
    "qatar": {
        "profile": "media",
        "base_wing": "Ala trasera media-alta (curvas rápidas enlazadas y alto estrés delantero).",
    },
    "lusail": {
        "profile": "media",
        "base_wing": "Ala trasera media-alta (curvas rápidas enlazadas y alto estrés delantero).",
    },
    "silverstone": {
        "profile": "media",
        "base_wing": "Ala trasera media-alta (estabilidad en Maggotts-Becketts).",
    },
    # Alta carga aerodinámica
    "imola": {
        "profile": "alta",
        "base_wing": "Ala trasera alta (frenadas fuertes, chicanes y apoyo en Acque Minerali).",
    },
    "interlagos": {
        "profile": "alta",
        "base_wing": "Ala trasera alta (sector 2 trabado y tracción en salida de Junção).",
    },
    "sao paulo": {
        "profile": "alta",
        "base_wing": "Ala trasera alta (sector 2 trabado y tracción en salida de Junção).",
    },
    "cota": {
        "profile": "alta",
        "base_wing": "Ala trasera alta (eses de alta velocidad en sector 1 y sector 3 técnico).",
    },
    "americas": {
        "profile": "alta",
        "base_wing": "Ala trasera alta (eses de alta velocidad en sector 1 y sector 3 técnico).",
    },
    "suzuka": {
        "profile": "alta",
        "base_wing": "Ala trasera alta (eses del sector 1 y curvas rápidas).",
    },
    "barcelona": {
        "profile": "alta",
        "base_wing": "Ala trasera alta (curvas largas de apoyo sostenido).",
    },
    "catalunya": {
        "profile": "alta",
        "base_wing": "Ala trasera alta (curvas largas de apoyo sostenido).",
    },
    "hungaroring": {
        "profile": "alta",
        "base_wing": "Ala trasera máxima (circuito trabado sin rectas largas).",
    },
    "monaco": {
        "profile": "alta",
        "base_wing": "Ala trasera máxima (máxima carga y tracción a baja velocidad).",
    },
}


def classify_track_aero(track_name: str) -> dict[str, str]:
    """Clasifica un circuito por perfil aerodinámico (baja / media / alta)."""
    cleaned = (track_name or "").strip()
    low = cleaned.lower()
    for key, info in TRACK_AERO_PROFILES.items():
        if key in low:
            return {
                "track_name": cleaned or "Unknown",
                "aero_profile": info["profile"],
                "base_wing_guidance": info["base_wing"],
                "known_track": "true",
            }
    return {
        "track_name": cleaned or "Unknown",
        "aero_profile": "media",
        "base_wing_guidance": "Perfil no catalogado: arrancar con carga aerodinámica media y ajustar según balance.",
        "known_track": "false",
    }


def _avg_pair(a: float | None, b: float | None) -> float | None:
    vals = [float(v) for v in (a, b) if v is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def generate_setup_advice(
    *,
    track_name: str,
    wear_by_wheel: dict[str, float | None],
    temp_by_wheel: dict[str, float | None],
    fuel_used_per_lap_l: float | None = None,
    fuel_margin_laps: float | None = None,
    can_save_a_stop: bool = False,
    sector_deltas: dict[str, Any] | None = None,
    car_name: str | None = None,
    laps_analyzed: int = 0,
    session_mode: str = "RACE",
) -> dict[str, Any]:
    """
    Genera recomendaciones estructuradas de Electrónica (TC, TC Slip, ABS, Brake Bias, Engine Map)
    y Aerodinámica (Ala trasera) diferenciadas para QUALY o RACE.

    Convención de `wear_by_wheel`: % de vida útil restante (100% = goma nueva, 50% = mitad de vida).
    """
    mode = (session_mode or "RACE").strip().upper()
    if mode in ("Q", "QUAL", "QUALIFY", "QUALIFYING", "CLASIFICACION", "CLASIFICACIÓN"):
        mode = "QUALY"
    elif mode in ("P", "PRAC", "PRACTICE", "PRÁCTICA", "PRACTICA", "TEST"):
        mode = "PRACTICE"
    elif mode in ("W", "WARMUP", "WARM-UP"):
        mode = "WARMUP"
    elif mode != "QUALY":
        mode = "RACE"

    aero_info = classify_track_aero(track_name)

    front_wear = _avg_pair(wear_by_wheel.get("FL"), wear_by_wheel.get("FR"))
    rear_wear = _avg_pair(wear_by_wheel.get("RL"), wear_by_wheel.get("RR"))
    front_temp = _avg_pair(temp_by_wheel.get("FL"), temp_by_wheel.get("FR"))
    rear_temp = _avg_pair(temp_by_wheel.get("RL"), temp_by_wheel.get("RR"))

    # Diferenciales de balance:
    # rear_more_worn_pct > 0 => las traseras tienen MENOS vida (se gastan más rápido que las delanteras)
    rear_more_worn_pct = (
        round(front_wear - rear_wear, 2)
        if front_wear is not None and rear_wear is not None
        else None
    )
    front_more_worn_pct = (
        round(rear_wear - front_wear, 2)
        if front_wear is not None and rear_wear is not None
        else None
    )
    rear_hotter_c = (
        round(rear_temp - front_temp, 2)
        if rear_temp is not None and front_temp is not None
        else None
    )
    front_hotter_c = (
        round(front_temp - rear_temp, 2)
        if front_temp is not None and rear_temp is not None
        else None
    )

    electronics: list[dict[str, str]] = []
    aerodynamics: list[dict[str, str]] = []

    # --- 1. REGLAS DE ELECTRÓNICA ---
    rear_overworked = (
        (rear_more_worn_pct is not None and rear_more_worn_pct >= 5.0)
        or (rear_hotter_c is not None and rear_hotter_c >= 6.0)
        or (rear_temp is not None and rear_temp >= 102.0)
    )
    front_overworked = (
        (front_more_worn_pct is not None and front_more_worn_pct >= 5.0)
        or (front_hotter_c is not None and front_hotter_c >= 6.0)
        or (front_temp is not None and front_temp >= 102.0)
    )

    tc_short = "-1 (PUSH)" if mode == "QUALY" else "BASE"
    tc_level = "ok"
    abs_bb_short = "BASE"
    abs_bb_level = "ok"
    if mode == "QUALY":
        map_short = "MAX PUSH"
    elif mode in ("PRACTICE", "WARMUP"):
        map_short = "BASE (TEST)"
    else:
        map_short = "ESTÁNDAR"
    map_level = "ok"
    wing_short = f"{aero_info['aero_profile'].upper()} · BASE"
    wing_level = "ok"

    if rear_overworked:
        severe_rear = (
            (rear_more_worn_pct is not None and rear_more_worn_pct >= 12.0)
            or (rear_temp is not None and rear_temp >= 108.0)
        )
        tc_step = "+2 clicks" if severe_rear else "+1 click"
        tc_short = "+2 TC" if severe_rear else "+1 TC"
        tc_level = "warn" if not severe_rear else "alert"
        reason_parts: list[str] = []
        if rear_more_worn_pct is not None and rear_more_worn_pct >= 5.0:
            reason_parts.append(
                f"desgaste trasero mayor al delantero (vida tras. {rear_wear:.1f}% vs del. {front_wear:.1f}%)"
            )
        if rear_hotter_c is not None and rear_hotter_c >= 6.0:
            reason_parts.append(
                f"temperatura trasera +{rear_hotter_c:.1f}°C sobre delanteras ({rear_temp:.1f}°C vs {front_temp:.1f}°C)"
            )
        elif rear_temp is not None and rear_temp >= 102.0:
            reason_parts.append(f"sobrecalentamiento trasero ({rear_temp:.1f}°C)")

        electronics.append(
            {
                "parameter": "TC / TC Slip",
                "action": f"Subir {tc_step} de TC / TC Slip",
                "reason": "; ".join(reason_parts).capitalize() + ". Reduce patinamiento en salida de curva.",
            }
        )
    elif mode == "QUALY":
        electronics.append(
            {
                "parameter": "TC / TC Slip",
                "action": "Bajar -1 click TC / TC Slip (modo vuelta rápida)",
                "reason": "Traseras dentro de ventana térmica: menos intervención para máxima aceleración en Qualy.",
            }
        )

    if front_overworked:
        severe_front = (
            (front_more_worn_pct is not None and front_more_worn_pct >= 12.0)
            or (front_temp is not None and front_temp >= 108.0)
        )
        bb_shift = "-1.0%" if severe_front else "-0.5% a -1.0%"
        abs_bb_short = "+1 ABS · BB -1%" if severe_front else "+1 ABS · BB -0.5%"
        abs_bb_level = "alert" if severe_front else "warn"
        reason_parts = []
        if front_more_worn_pct is not None and front_more_worn_pct >= 5.0:
            reason_parts.append(
                f"desgaste delantero mayor al trasero (vida del. {front_wear:.1f}% vs tras. {rear_wear:.1f}%)"
            )
        if front_hotter_c is not None and front_hotter_c >= 6.0:
            reason_parts.append(
                f"temperatura delantera +{front_hotter_c:.1f}°C sobre traseras ({front_temp:.1f}°C vs {rear_temp:.1f}°C)"
            )
        elif front_temp is not None and front_temp >= 102.0:
            reason_parts.append(f"sobrecalentamiento delantero ({front_temp:.1f}°C)")

        electronics.append(
            {
                "parameter": "ABS / Brake Bias",
                "action": f"Subir +1 ABS y mover Brake Bias hacia atrás ({bb_shift})",
                "reason": "; ".join(reason_parts).capitalize() + ". Alivia frenada y evita bloqueos en eje delantero.",
            }
        )
    elif mode == "QUALY":
        abs_bb_short = "BASE / +0.5% BB"
        electronics.append(
            {
                "parameter": "ABS / Brake Bias",
                "action": "Mantener ABS bajo y Brake Bias base (+0.5% si sobra estabilidad)",
                "reason": "En Qualy priorizá mordida inicial y frenada tardía con tanque liviano.",
            }
        )

    if mode == "QUALY":
        q_fuel_txt = (
            f" (~{round((5 * fuel_used_per_lap_l) + 1.5, 1)}L para 3 vueltas push)"
            if fuel_used_per_lap_l is not None and fuel_used_per_lap_l > 0
            else " (tanque mínimo: out + 3 push + in)"
        )
        map_short = "MAX PUSH"
        electronics.append(
            {
                "parameter": "Engine Map",
                "action": f"Engine Map máximo / Qualy Push{q_fuel_txt}",
                "reason": "Priorizar máxima potencia por vuelta sin ahorro de combustible.",
            }
        )
    elif (fuel_margin_laps is not None and fuel_margin_laps <= 1.5) or can_save_a_stop:
        map_short = "AHORRO · L&C"
        map_level = "alert" if (fuel_margin_laps is not None and fuel_margin_laps <= 1.0) else "warn"
        fuel_detail = (
            f"Consumo actual {fuel_used_per_lap_l:.2f} L/v"
            if fuel_used_per_lap_l is not None
            else "Margen de combustible ajustado"
        )
        margin_txt = (
            f" (margen {fuel_margin_laps:.1f} vueltas)"
            if fuel_margin_laps is not None
            else ""
        )
        electronics.append(
            {
                "parameter": "Engine Map",
                "action": "Pasar a Engine Map de ahorro (bajar 1-2 niveles + Lift & Coast)",
                "reason": f"{fuel_detail}{margin_txt}. Permite proteger autonomía o evitar una parada extra.",
            }
        )
    elif fuel_used_per_lap_l is not None:
        map_short = f"PUSH ({fuel_used_per_lap_l:.1f}L/v)"
        electronics.append(
            {
                "parameter": "Engine Map",
                "action": "Mantener Engine Map estándar / Push",
                "reason": f"Consumo controlado en {fuel_used_per_lap_l:.2f} L/v sin presión inmediata de combustible.",
            }
        )

    if not electronics:
        electronics.append(
            {
                "parameter": "Electrónica General",
                "action": "Mantener valores actuales de TC, ABS y Brake Bias",
                "reason": "Sin desbalance térmico ni de desgaste significativo (o datos insuficientes aún).",
            }
        )

    # --- 2. REGLAS DE AERODINÁMICA (ALA TRASERA) ---
    aerodynamics.append(
        {
            "parameter": "Perfil del Circuito",
            "action": f"Carga aerodinámica {aero_info['aero_profile'].upper()}",
            "reason": aero_info["base_wing_guidance"],
        }
    )

    front_limited_aero = (
        (front_more_worn_pct is not None and front_more_worn_pct >= 6.0)
        or (front_hotter_c is not None and front_hotter_c >= 7.0)
    )
    rear_limited_aero = (
        (rear_more_worn_pct is not None and rear_more_worn_pct >= 6.0)
        or (rear_hotter_c is not None and rear_hotter_c >= 7.0)
    )

    if front_limited_aero and not rear_limited_aero:
        wing_short = f"{aero_info['aero_profile'].upper()} · -1 CLICK"
        wing_level = "warn"
        aerodynamics.append(
            {
                "parameter": "Ala Trasera",
                "action": "Bajar 1 click de ala trasera",
                "reason": (
                    "FL/FR se castigan mucho antes que las traseras (subviraje / tren delantero sobrecargado). "
                    "Bajar 1 click ayuda a rotar el auto y descarga las gomas delanteras."
                ),
            }
        )
    elif rear_limited_aero and not front_limited_aero:
        wing_short = f"{aero_info['aero_profile'].upper()} · +1 CLICK"
        wing_level = "warn"
        aerodynamics.append(
            {
                "parameter": "Ala Trasera",
                "action": "Subir 1 click de ala trasera",
                "reason": (
                    "RL/RR se degradan o sobrecalientan mucho antes que las delanteras (sobreviraje / falta de apoyo trasero). "
                    "Subir 1 click estabiliza el tren trasero en tracción y curva rápida."
                ),
            }
        )
    else:
        aerodynamics.append(
            {
                "parameter": "Ala Trasera",
                "action": "Mantener ala trasera base del circuito",
                "reason": "Balance de desgaste y temperatura entre eje delantero y trasero dentro de rango parejo.",
            }
        )

    # Nota de validación con delta por sector si está disponible
    sector_note: str | None = None
    if sector_deltas:
        worst_sec = sector_deltas.get("worst_sector")
        worst_loss = sector_deltas.get("worst_sector_loss_s")
        if worst_sec is not None and worst_loss is not None and worst_loss >= 0.25:
            sector_note = (
                f"Mayor pérdida detectada en {worst_sec} (+{worst_loss:.3f}s respecto a tu mejor sector). "
                "Usá ese sector como referencia para validar si el ajuste de ala/electrónica mejora tu delta."
            )

    # Clasificación resumida del balance del auto
    if front_overworked and not rear_overworked:
        balance_diagnosis = "Limitado por eje delantero (subviraje / sobrecarga en frenada)"
    elif rear_overworked and not front_overworked:
        balance_diagnosis = "Limitado por eje trasero (sobreviraje / estrés en tracción)"
    elif front_overworked and rear_overworked:
        balance_diagnosis = "Sobrecarga térmica/desgaste en ambos ejes (revisar presiones y ritmo)"
    else:
        balance_diagnosis = "Balance equilibrado"

    return {
        "session_mode": mode,
        "track_name": aero_info["track_name"],
        "car_name": car_name,
        "laps_analyzed": laps_analyzed,
        "aero_profile": aero_info["aero_profile"],
        "balance_diagnosis": balance_diagnosis,
        "metrics": {
            "wear_by_wheel": wear_by_wheel,
            "temp_by_wheel": temp_by_wheel,
            "front_wear_avg_pct": front_wear,
            "rear_wear_avg_pct": rear_wear,
            "front_temp_avg_c": front_temp,
            "rear_temp_avg_c": rear_temp,
            "fuel_used_per_lap_l": fuel_used_per_lap_l,
            "fuel_margin_laps": fuel_margin_laps,
        },
        "overlay_cards": {
            "TC": {"label": "TC / SLIP", "value": tc_short, "level": tc_level},
            "ABS_BB": {"label": "ABS / BB", "value": abs_bb_short, "level": abs_bb_level},
            "MAP": {"label": "ENGINE MAP", "value": map_short, "level": map_level},
            "WING": {"label": "ALA TRAS.", "value": wing_short, "level": wing_level},
        },
        "electronics": electronics,
        "aerodynamics": aerodynamics,
        "sector_focus": sector_note,
    }
