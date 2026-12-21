"""Puente liviano en consola de LMU_Data -> FastAPI (reutilizando TireMonitor con telemetría completa)."""

from __future__ import annotations

import time
from typing import Any
import requests

from src.tire_monitor import TireMonitor

API_URL = "http://127.0.0.1:8000"


def _post_json_safe(
    session: requests.Session,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    try:
        resp = session.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"[LMU Bridge Warning] Error en POST {url}: {exc}")
        return None


def main():
    print("[LMU Direct] Conectando a LMU_Data...")
    monitor = TireMonitor()
    http = requests.Session()

    if not monitor.connect():
        print("[LMU Direct] No se pudo enlazar con LMU_Data (¿está abierto Le Mans Ultimate?).")
        http.close()
        return

    snap = monitor.poll()
    last_completed_laps = snap.lap_number if snap else 0
    current_stint = 1
    last_monitor_stint = snap.stint_number if snap else 1
    tyre_life = 0
    lap_start_fuel = snap.fuel_liters if snap else 0.0

    _post_json_safe(
        http,
        f"{API_URL}/reset",
        {
            "sim": "LMU",
            "track_name": snap.track_name if snap else "Unknown",
            "car_name": snap.vehicle_name if snap else "Unknown",
            "compound": snap.compound if snap else "Medium",
            "track_temp": 25.0,
        },
    )

    print(
        f"[LMU Direct] Sesión activa -> Piloto: {snap.driver_name if snap else 'N/A'} | "
        f"Auto: {snap.vehicle_name if snap else 'N/A'} | "
        f"Pista: {snap.track_name if snap else 'Unknown'} | "
        f"Vueltas base: {last_completed_laps}"
    )

    try:
        while True:
            snap = monitor.poll()
            if snap is not None:
                completed_laps = snap.lap_number
                real_fuel = snap.fuel_liters

                # Detectar inicio de sesión nueva
                if completed_laps < last_completed_laps:
                    print("\n[LMU Direct] Nueva sesión detectada -> Reseteando ingeniero...")
                    monitor.reset_session()
                    _post_json_safe(
                        http,
                        f"{API_URL}/reset",
                        {
                            "sim": "LMU",
                            "track_name": snap.track_name,
                            "car_name": snap.vehicle_name or "Unknown",
                            "compound": snap.compound,
                            "track_temp": 25.0,
                        },
                    )
                    last_completed_laps = completed_laps
                    current_stint = 1
                    last_monitor_stint = 1
                    tyre_life = 0
                    lap_start_fuel = real_fuel

                if lap_start_fuel <= 0.0 and real_fuel > 0.0:
                    lap_start_fuel = real_fuel
                elif (lap_start_fuel > 0.0 and real_fuel > lap_start_fuel + 1.0) or (
                    snap.stint_number > last_monitor_stint
                ):
                    current_stint += 1
                    last_monitor_stint = max(last_monitor_stint, snap.stint_number)
                    tyre_life = 0
                    lap_start_fuel = real_fuel

                if completed_laps > last_completed_laps and completed_laps > 0:
                    last_completed_laps = completed_laps
                    tyre_life += 1
                    lap_time = snap.last_lap_time
                    fuel_used = round(lap_start_fuel - real_fuel, 3)
                    lap_start_fuel = real_fuel

                    if lap_time > 0:
                        api_compound = (
                            snap.compound.upper()
                            if snap.compound.upper() in ("SOFT", "MEDIUM", "HARD")
                            else "MEDIUM"
                        )
                        payload = {
                            "lap_number": completed_laps,
                            "total_laps": snap.max_laps if snap.max_laps is not None else 50,
                            "lap_time_seconds": round(lap_time, 3),
                            "compound": api_compound,
                            "tyre_life": tyre_life,
                            "stint": current_stint,
                            "track_temp": snap.track_temp_c if snap.track_temp_c is not None else 25.0,
                            "air_temp": snap.air_temp_c if snap.air_temp_c is not None else 20.0,
                            "fuel_remaining_liters": round(real_fuel, 2),
                            "fuel_used_liters": fuel_used if fuel_used > 0 else None,
                            "sim": "LMU",
                            "track_name": snap.track_name,
                            "car_name": snap.vehicle_name or "Unknown",
                            "s1_seconds": snap.last_s1_s,
                            "s2_seconds": snap.last_s2_s,
                            "s3_seconds": snap.last_s3_s,
                            "tyre_wear_avg": snap.avg_wear_pct,
                            "wear_laps_remaining": snap.critical_laps_remaining,
                            "gap_ahead": snap.gap_ahead if snap.gap_ahead >= 0 else None,
                            "is_in_lap": snap.last_lap_in_pit or snap.in_pits,
                            "is_out_lap": tyre_life == 1,
                            "is_fcy_sc": bool(snap.last_lap_had_fcy),
                        }

                        res = _post_json_safe(http, f"{API_URL}/lap", payload, timeout=3.0)
                        if res is not None:
                            strat = res.get("strategy", {})
                            sd = res.get("sector_deltas", {})
                            sec_txt = (
                                f" | Peor {sd['worst_sector']}: {sd['worst_sector_loss_s']:+.3f}s"
                                if sd.get("worst_sector") and sd.get("worst_sector_loss_s") is not None
                                else ""
                            )
                            print(
                                f"[Vuelta {completed_laps}] Tiempo: {lap_time:.3f}s | "
                                f"Stint {current_stint} ({tyre_life}v) | Fuel: {real_fuel:.1f}L{sec_txt} | "
                                f"Ingeniero: {strat.get('Decision')}"
                            )

            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n[LMU Direct] Detenido.")
    finally:
        http.close()
        monitor.close()


if __name__ == "__main__":
    main()
